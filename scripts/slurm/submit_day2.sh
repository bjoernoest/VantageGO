#!/usr/bin/env bash
# Day 2 of the CAFA5 paper runs: zero-shot v3 on the evaluation proteins and the gated hybrid (CAFA5STACK_EXT_RUN.md 3.7.2).
# Run on the login node from the repository root once the five v3 folds (submit_day1.sh) and their evaluation
# (python -m cafa5stack.extensions.zero_shot --evaluate --xcal --run-id v3) are done:
#
#   bash scripts/slurm/submit_day2.sh --dry-run          # print the plan and the sbatch calls, submit nothing
#   bash scripts/slurm/submit_day2.sh --a30-partition gpu --a30-gres gpu:nvidia_a30:1
#
#   CPU  cafa5ext_fit_saveoof   only if data_cafa5stack/ext/oof/stack_plus/ is incomplete: the extended stacker's held-out scores
#   CPU  cafa5ext_zsh_oof       gate fitted on the other folds' tail cells; hybrid against ext_plus out-of-fold, by the rule
#                               fixed in zs_hybrid.py -> reports/cafa5stack_ext/zs_hybrid/ext_plus_v3/ (paired.tsv, decision.json)
#   A30  cafa5ext_zsv_final     zero-shot v3 trained on every training protein with the folds' options (refused if they differ
#                               from fold0.json) -> reports/cafa5stack_ext/zero_shot_v3/predictions.tsv (cross-fold calibrated)
#   CPU  cafa5ext_zsh_final     the hybrid file -> reports/cafa5stack_ext/zs_hybrid_ext_plus_v3/predictions.tsv
#   CPU  cafa5ext_zs_score      (GT) ONE look: zero-shot v3 alone -> reports/cafa5stack_ext/zero_shot_v3/cells.tsv
#   CPU  cafa5ext_zsh_score     (GT) ONE look at the hybrid, only if decision.json qualifies (otherwise exit 1, nothing logged);
#                               after cafa5ext_zs_score (afterany), since both rewrite extension_results.tsv
#   CPU  cafa5ext_zsv_paper     (GT, rescoring) paper_data report and paper_vocab with v3 as the zero-shot model; waits for both
#                               scores with afterany, so it also runs when the hybrid did not qualify
# (GT): reads the CAFA5 ground truth and logs it in reports/cafa5/final_runs.log. Nothing else reads it. A model that already
# has a cells.tsv is not scored again (the script refuses; --skip score / hscore).
#
# Options:
#   --skip saveoof,oof,final,hfinal,score,hscore,paper   leave out steps (later steps then use the files already there)
#   --zs-args "..."                   the zero-shot options (default: ZS_V3_ARGS of config.sh, the string day 1 trained the
#                                     folds with; pass the same --text-model if day 1 had one)
#   --base ext_plus                   the fixed-list system of the hybrid
#   --a30-partition NAME              partition of the A30s (default: PARTITION_GPU from site.env, else the cluster default;
#                                     refused when that is the Blackwell partition debug)
#   --a30-gres gpu:nvidia_a30:1       gres of the A30 job (default: GRES_GPU from site.env, else gpu:1)
#   --time-final 36:00:00             time of the final zero-shot training (capped at the partition's MaxTime)
#   --cpus 16                         cores of the CPU jobs
#   --run-id ID                       log folder name (logs/<ID>/, jobs.tsv lists every job)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SKIP="" ZS_ARGS_IN="" BASE_SYS=ext_plus CPUS=16 TIME_FINAL=36:00:00 BW_PARTITION=debug
RUN_ID=day2_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --skip) SKIP=$2; shift ;;
    --zs-args) ZS_ARGS_IN=$2; shift ;;
    --base) BASE_SYS=$2; shift ;;
    --a30-partition) PARTITION_GPU=$2; shift ;;
    --a30-gres) A30_GRES=$2; shift ;;
    --time-final) TIME_FINAL=$2; shift ;;
    --cpus) CPUS=$2; shift ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,32p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }

# ------------------------------------------------------------------------------------------ settings
ZS_FOLD_ARGS=${ZS_ARGS_IN:-$ZS_V3_ARGS}
ZS_RUN_ID=$(sed -n 's/.*--run-id[ =]\([^ ]*\).*/\1/p' <<< "$ZS_FOLD_ARGS")
[ -n "$ZS_RUN_ID" ] || { echo "the zero-shot options have no --run-id: $ZS_FOLD_ARGS" >&2; exit 2; }
export ZS_FOLD_ARGS ZS_RUN_ID ZSH_BASE=$BASE_SYS ZS_FINAL_VARIANT=xcal
: "${A30_GRES:=${GRES_GPU:-gpu:1}}" "${GPU_CPUS:=8}" "${GPU_MEM:=64G}"
RUN=data_cafa5stack/ext/zero_shot/$ZS_RUN_ID
ZS_OUT=reports/cafa5stack_ext/zero_shot_$ZS_RUN_ID
H_TAG=${BASE_SYS}_$ZS_RUN_ID
H_OUT=reports/cafa5stack_ext/zs_hybrid_$H_TAG
SAVEOOF=0
if [ "$BASE_SYS" = ext_plus ] && ! skipped saveoof && ! skipped oof; then
  for f in 0 1 2 3 4; do for a in BPO MFO CCO; do
    [ -e "data_cafa5stack/ext/oof/stack_plus/fold${f}_${a}.npz" ] || SAVEOOF=1
  done; done
fi

to_minutes() {  # Slurm time ([D-]HH:MM:SS, HH:MM:SS, MM, UNLIMITED) -> minutes
  local t=$1 d=0 a b c
  case "$t" in UNLIMITED|INFINITE|"") echo 999999; return ;; esac
  if [[ $t == *-* ]]; then d=${t%%-*}; t=${t#*-}; fi
  IFS=: read -r a b c <<< "$t"
  if [ -n "${c:-}" ]; then echo $(( 10#$d * 1440 + 10#$a * 60 + 10#$b ));
  else echo $(( 10#$d * 1440 + 10#$a )); fi
}

# ------------------------------------------------------------------------------------------ checks
if [ "$DRY" != 1 ]; then
  need() { local f; for f in "$@"; do [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }; done; }
  need data_cafa5/processed/proteins.parquet data_cafa5/raw/eval/full_evaluation/IA_t0.tsv
  skipped oof || need "$RUN"/fold{0,1,2,3,4}.json
  if [ "$BASE_SYS" != ext_plus ] && ! skipped oof; then
    echo "note: --base $BASE_SYS: its out-of-fold matrices must exist (zs_hybrid.BASES); only ext_plus is refitted here" >&2
  fi
  skipped final || need "$RUN/fold0.json" "$RUN/xcal.json"
  skipped hfinal || need "reports/cafa5stack_ext/$BASE_SYS/predictions.tsv"
  if skipped oof && ! skipped hfinal; then need "reports/cafa5stack_ext/zs_hybrid/$H_TAG/gate.json"; fi
  if skipped final && ! skipped hfinal; then need "$RUN/final_rows.txt"; fi
  if skipped final && ! skipped score; then need "$ZS_OUT/predictions.tsv"; fi
  if skipped hfinal && ! skipped hscore; then need "$H_OUT/predictions.tsv"; fi
  for pair in "score:$ZS_OUT" "hscore:$H_OUT"; do
    if ! skipped "${pair%%:*}" && [ -e "${pair#*:}/cells.tsv" ]; then
      echo "${pair#*:}/cells.tsv exists: that model has had its one look (--skip ${pair%%:*})" >&2; exit 1
    fi
  done
  if [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    echo "WARNING: uncommitted changes in tracked files: the jobs run the working tree as it is; commit first so results can be traced" >&2
  fi
  # the final training reads the term features the folds cached; the model is fetched only if that cache is missing
  if ! skipped final && [[ "$ZS_FOLD_ARGS" == *"--text-source sentence-transformers"* ]]; then
    TM=$(sed -n 's/.*--text-model[ =]\([^ ]*\).*/\1/p' <<< "$ZS_FOLD_ARGS")
    case "${TM:-minilm}" in
      minilm|pubmedbert)
        echo "zero-shot term text: making sure ${TM:-minilm} is cached (python -m gobp.features.term --fetch-only)"
        ( . "$HERE/env.sh" >/dev/null 2>&1; python -m gobp.features.term --fetch-only --text-model "${TM:-minilm}" ) || {
          echo "ERROR: could not load or download the text model ${TM:-minilm} on this node (see submit_day1.sh)." >&2; exit 1; } ;;
    esac
  fi
fi

# ------------------------------------------------------------------------------------------ the A30 partition and time
A30_PART=${PARTITION_GPU:-}
if [ -z "$A30_PART" ] && command -v sinfo >/dev/null 2>&1; then
  A30_PART=$(sinfo -h -o "%P" 2>/dev/null | sed -n 's/\*$//p' | head -1 || true)   # the cluster default (marked with *)
fi
if ! skipped final && [ -n "$A30_PART" ] && [ "$A30_PART" = "$BW_PARTITION" ] && [ "$DRY" != 1 ]; then
  echo "ERROR: the A30 job would go to the Blackwell partition $BW_PARTITION. Pass --a30-partition <name>." >&2; exit 1
fi
PARTITION_GPU=$A30_PART
if [ -n "$A30_PART" ] && command -v scontrol >/dev/null 2>&1; then
  MAXT=$(scontrol show partition "$A30_PART" 2>/dev/null | grep -o 'MaxTime=[^ ]*' | head -1 | cut -d= -f2 || true)
  if [ -n "$MAXT" ] && [ "$(to_minutes "$MAXT")" -lt "$(to_minutes "$TIME_FINAL")" ]; then
    echo "WARNING: $A30_PART allows at most $MAXT; the final zero-shot training gets $MAXT instead of $TIME_FINAL" >&2
    TIME_FINAL=$MAXT
  fi
fi

# ------------------------------------------------------------------------------------------ submission
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
EXPORT_BASE="ALL,ROOT=$ROOT,DEV=0,RUN_ID=$RUN_ID"
BASE=(--parsable)
if [ -n "${ACCOUNT:-}" ]; then BASE+=(--account "$ACCOUNT"); fi
if [ -n "${QOS:-}" ]; then BASE+=(--qos "$QOS"); fi
res_a30() { R=(--gres "$A30_GRES" --cpus-per-task "$GPU_CPUS" --mem "$GPU_MEM" --time "$1"); [ -z "${PARTITION_GPU:-}" ] || R+=(--partition "$PARTITION_GPU"); }
res_cpu() { R=(--cpus-per-task "$CPUS" --mem "$1" --time "$2"); [ -z "${PARTITION_CPU:-}" ] || R+=(--partition "$PARTITION_CPU"); }
job() {  # job <stage> <dependency|"">
  local stage=$1 dep=$2 opts jid
  opts=("${BASE[@]}" --export "$EXPORT_BASE" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep" --kill-on-invalid-dep=yes); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5stack_ext.sbatch" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
any() { local d="" j; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}afterany:$j"; done; echo "$d"; }
ok() { local d="" j; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}afterok:$j"; done; echo "$d"; }

S="" O="" F="" HF="" ZS="" HS=""
# the GPU job first: it is the longest
if ! skipped final; then res_a30 "$TIME_FINAL"; F=$(job cafa5ext_zsv_final ""); fi
if [ "$SAVEOOF" = 1 ]; then res_cpu 160G 24:00:00; S=$(job cafa5ext_fit_saveoof ""); fi
if ! skipped oof; then res_cpu 160G 12:00:00; O=$(job cafa5ext_zsh_oof "$(ok "$S")"); fi
if ! skipped hfinal; then res_cpu 160G 12:00:00; HF=$(job cafa5ext_zsh_final "$(ok "$O" "$F")"); fi
if ! skipped score; then res_cpu 160G 12:00:00; ZS=$(job cafa5ext_zs_score "$(ok "$F")"); fi
# the two looks one after the other: each rewrites extension_results.tsv
if ! skipped hscore; then
  d=$(ok "$HF"); z=$(any "$ZS"); res_cpu 160G 12:00:00; HS=$(job cafa5ext_zsh_score "${d}${d:+${z:+,}}${z}")
fi
if ! skipped paper; then res_cpu 160G 24:00:00; job cafa5ext_zsv_paper "$(any "$ZS" "$HS")" >/dev/null; fi

echo
echo "day 2 run $RUN_ID at commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown) (logs in $LOGDIR):"
if command -v column >/dev/null 2>&1; then column -t -s$'\t' "$JOBS_TSV"; else cat "$JOBS_TSV"; fi
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "zero-shot options: $ZS_FOLD_ARGS (run $ZS_RUN_ID; A30 $PARTITION_GPU, $A30_GRES, $TIME_FINAL)"
[ "$SAVEOOF" != 1 ] || echo "data_cafa5stack/ext/oof/stack_plus/ was incomplete: cafa5ext_fit_saveoof refits the extended stacker first"
echo "results: reports/cafa5stack_ext/zs_hybrid/$H_TAG/ (decision.json, paired.tsv, tail_ap_summary.tsv, tail_recovery.tsv),"
echo "         $ZS_OUT/cells.tsv, $H_OUT/cells.tsv (if it qualified), reports/cafa5/paper_data/, reports/cafa5stack_ext/extension_results.tsv"
