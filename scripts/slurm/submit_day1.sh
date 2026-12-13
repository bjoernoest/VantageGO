#!/usr/bin/env bash
# Day 1 of the CAFA5 paper runs: every job that does not wait for another result, in one go. Run on the login node from
# the repository root after `git pull` (and after the smoke tests of the three submit scripts):
#
#   bash scripts/slurm/submit_day1.sh --dry-run          # print the plan and the sbatch calls, submit nothing
#   bash scripts/slurm/submit_day1.sh                    # submit (first a 10-minute job on a Blackwell: can this torch use it?)
#   bash scripts/slurm/submit_day1.sh --no-check-torch   # submit without that check
#
# Where the jobs go (8 A30s via --gres=gpu:1, 2 Blackwells via the debug partition):
#   A30        zero-shot v3 out-of-fold, folds 0-4 (submitted first: the critical path)                       up to 24 h each
#   A30        architecture ladder: mlp_prior, joint_mlp, joint_res0, joint_mlp_noprior   (GT)                 ~1-2 h each
#   A30        neighbours: gnn_1hop, gnn_rerank, gnn_rerank_blind, gnn_rerank_shuffle     (GT)                 ~1-3 h each
#   Blackwell  neighbours: gnn_e34 (scores every STRING edge per step; big chunks)        (GT)                 ~2-6 h
#   Blackwell  explanations: the GNN retrained and explained                                                    ~2-4 h
#   CPU        architecture fusions (GT), both reports (GT, afterany), explanation cases / exact / stacker refit /
#              report, zero-shot v2 evaluation with the parent baseline, extension stacker held-out scores
# (GT): reads the CAFA5 ground truth once and logs it (reports/cafa5ctrl/final_runs.log). Nothing else reads it.
#
# The Blackwell jobs fall back to A30s when the debug partition's MaxTime is below --bw-min-time (default 06:00:00), when
# the torch check finds no kernels for the card (Blackwell needs a CUDA 12.8+ build), or with --no-blackwell. Options:
#   --skip zs,arch,nbr,explain,cpu    leave out groups (cpu = zero-shot v2 evaluation and the stacker held-out scores)
#   --zs-folds 0,1,2,3,4              only these zero-shot folds
#   --nbr-variants gnn_1hop,gnn_rerank,gnn_rerank_blind,gnn_rerank_shuffle,gnn_e34   only these neighbour variants (the
#                                     report always waits for the ones submitted and rescores every finished variant)
#   --explain-steps cases,exact,gnn,stacker,report   only these explanation steps (later steps use earlier outputs)
#   --text-model M                    zero-shot v3 term text model (default minilm through the sentence-transformers
#                                     package; also a local folder, pubmedbert or a Hugging Face name)
#   --zs-args "..."                   replace the whole zero-shot v3 option string (default below)
#   --a30-partition NAME              partition of the A30s (default: PARTITION_GPU from site.env, else the cluster default;
#                                     the script refuses when that is the Blackwell partition)
#   --a30-gres gpu:nvidia_a30:1       gres of the A30 jobs (default: GRES_GPU from site.env, else gpu:1)
#   --bw-partition debug  --bw-gres gpu:1  --bw-min-time 06:00:00  --no-blackwell  --no-check-torch
#   --cpus 32                         cores of the CPU jobs (the stacker fits and bootstraps use them all)
#   --run-id ID                       log folder name (logs/<ID>/, jobs.tsv lists every job)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
DRY=0 SKIP="" TEXT_MODEL="" ZS_ARGS_IN="" USE_BW=1 CHECK_TORCH=1 ZS_FOLDS=0,1,2,3,4
NBR_VARIANTS=gnn_1hop,gnn_rerank,gnn_rerank_blind,gnn_rerank_shuffle,gnn_e34 EXPLAIN_STEPS=cases,exact,gnn,stacker,report
BW_PARTITION=debug BW_GRES=gpu:1 BW_MIN_TIME=06:00:00 CPUS=32 RUN_ID=day1_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --skip) SKIP=$2; shift ;;
    --zs-folds) ZS_FOLDS=$2; shift ;;
    --nbr-variants) NBR_VARIANTS=$2; shift ;;
    --explain-steps) EXPLAIN_STEPS=$2; shift ;;
    --text-model) TEXT_MODEL=$2; shift ;;
    --zs-args) ZS_ARGS_IN=$2; shift ;;
    --a30-partition) PARTITION_GPU=$2; shift ;;
    --a30-gres) A30_GRES=$2; shift ;;
    --bw-partition) BW_PARTITION=$2; shift ;;
    --bw-gres) BW_GRES=$2; shift ;;
    --bw-min-time) BW_MIN_TIME=$2; shift ;;
    --no-blackwell) USE_BW=0 ;;
    --no-check-torch) CHECK_TORCH=0 ;;
    --cpus) CPUS=$2; shift ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,30p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
has_step() { [[ ",$EXPLAIN_STEPS," == *",$1,"* ]]; }

# ------------------------------------------------------------------------------------------ settings
ZS_FOLD_ARGS=${ZS_ARGS_IN:-$ZS_V3_ARGS}   # config.sh; submit_day2.sh trains the final model with the same string
if [ -n "$TEXT_MODEL" ]; then ZS_FOLD_ARGS="$ZS_FOLD_ARGS --text-model $TEXT_MODEL"; fi
export ZS_FOLD_ARGS ZS_RUN_ID=v2   # ZS_RUN_ID: the existing v2 run that cafa5ext_zs_eval re-evaluates (parent baseline)
: "${A30_GRES:=${GRES_GPU:-gpu:1}}" "${GPU_CPUS:=8}" "${GPU_MEM:=64G}"
# day 1 measured on A30s: GNN-type trainings 1.2-2 h; the reranker 7-18 min per epoch (one seed not finished in 6 h)
: "${TIME_ZS:=24:00:00}" "${TIME_GNN:=06:00:00}" "${TIME_RERANK:=48:00:00}" "${TIME_E34_A30:=24:00:00}" "${TIME_E34_BW:=12:00:00}"
: "${TIME_EXPLAIN_GNN:=12:00:00}"
E34_CHUNK_BW="--edge-chunk 20000000"    # 80+ GB: few, large checkpointed chunks
E34_CHUNK_A30="--edge-chunk 2000000"    # 24 GB

to_minutes() {  # Slurm time ([D-]HH:MM:SS, MM:SS, MM, UNLIMITED) -> minutes
  local t=$1 d=0 a b c
  case "$t" in UNLIMITED|INFINITE|"") echo 999999; return ;; esac
  if [[ $t == *-* ]]; then d=${t%%-*}; t=${t#*-}; fi
  IFS=: read -r a b c <<< "$t"
  if [ -n "${c:-}" ]; then echo $(( 10#$d * 1440 + 10#$a * 60 + 10#$b ));
  elif [ -n "${b:-}" ]; then echo $(( 10#$d * 1440 + 10#$a ));
  else echo $(( 10#$d * 1440 + 10#$a )); fi
}
hhmm() { printf '%02d:%02d:00' $(( $1 / 60 )) $(( $1 % 60 )); }
min_time() { local a b; a=$(to_minutes "$1"); b=$(to_minutes "$2"); hhmm $(( a < b ? a : b )); }

# ------------------------------------------------------------------------------------------ checks
if [ "$DRY" != 1 ]; then
  need() { local group=$1; shift; for f in "$@"; do
    [ -e "$f" ] || { echo "missing for $group: $f (or --skip $group)" >&2; exit 1; }; done; }
  need common data_cafa5/processed/proteins.parquet data_cafa5/processed/x_prott5.npy data_cafa5/raw/eval/full_evaluation/IA_t0.tsv
  [ -e data_cafa5stack/folds.tsv ] || [ -e data_cafa5stack/folds.tsv.gz ] || { echo "missing data_cafa5stack/folds.tsv(.gz)" >&2; exit 1; }
  skipped arch || need arch reports/cafa5/mlp/mlp_prott5_taxon/predictions.tsv reports/cafa5/gnn/gnn_string/predictions.tsv \
    reports/cafa5ctrl/gnn/gnn_empty/predictions.tsv
  skipped nbr || need nbr reports/cafa5/gnn/gnn_string/predictions.tsv reports/cafa5ctrl/gnn/gnn_empty/predictions.tsv \
    reports/cafa5ext/gnn/gnn_att/predictions.tsv
  skipped explain || need explain reports/cafa5stack/stack_all/predictions.tsv reports/cafa5stack/use_stack.tsv data_cafa5stack/targets/rows.txt \
    data_cafa5stack/oof/rows_fold0.txt
  skipped cpu || need cpu data_cafa5stack/ext/zero_shot/v2
  for p in arch neighbours; do
    f=reports/cafa5ctrl/${p}_plan.txt
    if [ ! -s "$f" ]; then
      echo "writing $f (commit it: it records the plan before the runs)"
      ( . "$HERE/env.sh" >/dev/null 2>&1; python -m "cafa5ctrl.$p" plan > "$f" ) \
        || echo "WARNING: could not write $f (activate the environment and run the plan command yourself)" >&2
    fi
  done
  if [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    echo "WARNING: uncommitted changes in tracked files: the jobs run the working tree as it is; commit first so results can be traced" >&2
  fi
  # the zero-shot term text: MiniLM through the sentence-transformers package. The folds run on nodes that may have no
  # internet, so the model is fetched here, on the login node, into data/raw/hf (nothing is fetched if it is there).
  if ! skipped zs && [[ "$ZS_FOLD_ARGS" == *"--text-source sentence-transformers"* ]] && [ ! -d "${TEXT_MODEL:-/nonexistent}" ]; then
    case "${TEXT_MODEL:-minilm}" in
      minilm|pubmedbert) KEY=${TEXT_MODEL:-minilm}
        echo "zero-shot term text: making sure $KEY is cached (python -m gobp.features.term --fetch-only)"
        ( . "$HERE/env.sh" >/dev/null 2>&1; python -m gobp.features.term --fetch-only --text-model "$KEY" ) || {
          echo "ERROR: could not load or download the text model $KEY on this node; the zero-shot folds would fail." >&2
          echo "       Fetch it where there is internet (python -m gobp.features.term --fetch-only) or pass --text-model <folder>." >&2
          exit 1; } ;;
      *) echo "zero-shot term text: $TEXT_MODEL (loaded by the sentence-transformers package in each fold)" ;;
    esac
  fi
fi

# ------------------------------------------------------------------------------------------ the A30 partition
A30_PART=${PARTITION_GPU:-}
if [ -z "$A30_PART" ] && command -v sinfo >/dev/null 2>&1; then
  A30_PART=$(sinfo -h -o "%P" 2>/dev/null | sed -n 's/\*$//p' | head -1 || true)   # the cluster default (marked with *)
fi
echo "A30 jobs go to partition: ${A30_PART:-<cluster default>}${PARTITION_GPU:+ (PARTITION_GPU)}, gres $A30_GRES; Blackwell gres ${BW_GRES:-<none>}"
if [ -n "$A30_PART" ] && [ "$A30_PART" = "$BW_PARTITION" ] && [ "$DRY" != 1 ]; then
  echo "ERROR: the A30 jobs would go to the Blackwell partition $BW_PARTITION (PARTITION_GPU or the cluster default)." >&2
  echo "       Pass the A30 partition: --a30-partition <name>   (sinfo -o \"%20P %30G %6D %10l\" lists partitions and GPUs)" >&2
  exit 1
fi
PARTITION_GPU=$A30_PART

# ------------------------------------------------------------------------------------------ Blackwell or A30?
BW_REASON=""
if [ "$USE_BW" = 1 ]; then
  if command -v scontrol >/dev/null 2>&1; then
    BW_MAX=$(scontrol show partition "$BW_PARTITION" 2>/dev/null | grep -o 'MaxTime=[^ ]*' | head -1 | cut -d= -f2 || true)
    if [ -z "$BW_MAX" ]; then USE_BW=0; BW_REASON="partition $BW_PARTITION not found";
    elif [ "$(to_minutes "$BW_MAX")" -lt "$(to_minutes "$BW_MIN_TIME")" ]; then
      USE_BW=0; BW_REASON="$BW_PARTITION MaxTime $BW_MAX is below $BW_MIN_TIME"; fi
  else
    BW_MAX=UNLIMITED; BW_REASON=""
    [ "$DRY" = 1 ] || { USE_BW=0; BW_REASON="no scontrol on this machine"; }
  fi
fi
if [ "$USE_BW" = 1 ] && [ "$CHECK_TORCH" = 1 ] && [ "$DRY" != 1 ]; then
  echo "checking torch on a $BW_PARTITION GPU (waits for a 10-minute allocation) ..."
  out=$(srun -p "$BW_PARTITION" ${BW_GRES:+--gres="$BW_GRES"} --time 00:10:00 bash -c \
    '. scripts/slurm/env.sh >/dev/null 2>&1; python -c "import torch; c=torch.cuda.get_device_capability(0); a=f\"sm_{c[0]}{c[1]}\"; print(torch.__version__, torch.cuda.get_device_name(0), a, \"OK\" if a in torch.cuda.get_arch_list() else \"NO_KERNELS\")"' 2>&1 | tail -1) || true
  echo "  $out"
  case "$out" in *" OK") ;; *) USE_BW=0; BW_REASON="torch check: ${out:-no answer}" ;; esac
fi
if [ "$USE_BW" = 1 ]; then
  E34_WHERE=bw; EXPL_WHERE=bw
  E34_TIME=$(min_time "$TIME_E34_BW" "$BW_MAX"); EXPL_TIME=$(min_time "$TIME_EXPLAIN_GNN" "$BW_MAX")
  echo "Blackwell ($BW_PARTITION, MaxTime ${BW_MAX}): gnn_e34 ($E34_TIME) and the explanation GNN ($EXPL_TIME)"
else
  E34_WHERE=a30; EXPL_WHERE=a30; E34_TIME=$TIME_E34_A30; EXPL_TIME=$TIME_EXPLAIN_GNN
  echo "no Blackwell jobs${BW_REASON:+ ($BW_REASON)}: gnn_e34 and the explanation GNN go to A30s"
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
res_bw() { R=(--partition "$BW_PARTITION" --cpus-per-task "$GPU_CPUS" --mem "$GPU_MEM" --time "$1"); [ -z "$BW_GRES" ] || R+=(--gres "$BW_GRES"); }
res_gpu() { if [ "$1" = bw ]; then res_bw "$2"; else res_a30 "$2"; fi; }
res_cpu() { R=(--cpus-per-task "$CPUS" --mem "$1" --time "$2"); [ -z "${PARTITION_CPU:-}" ] || R+=(--partition "$PARTITION_CPU"); }
job() {  # job <sbatch file> <stage> <dependency|""> [extra exports without commas]
  local file=$1 stage=$2 dep=$3 extra=${4:-} opts jid
  opts=("${BASE[@]}" --export "$EXPORT_BASE${extra:+,$extra}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ -n "$dep" ]; then opts+=(--dependency "$dep" --kill-on-invalid-dep=yes); fi
  jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/$file" "$stage"); jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$jid"
}
any() { local d="" j; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}afterany:$j"; done; echo "$d"; }
ok() { local d="" j; for j in "$@"; do [ -n "$j" ] && d="${d:+$d,}afterok:$j"; done; echo "$d"; }
EXT=stage_cafa5stack_ext.sbatch CTRL=stage_cafa5ctrl.sbatch

# 1. zero-shot v3 folds (A30), first in the queue
if ! skipped zs; then
  for f in ${ZS_FOLDS//,/ }; do res_a30 "$TIME_ZS"; job "$EXT" "cafa5ext_zsv_$f" "" >/dev/null; done
fi
# 2. architecture ladder (A30) + fusions (CPU) + report after all (CPU, afterany)
if ! skipped arch; then
  A=()
  for v in mlp_prior joint_mlp joint_res0 joint_mlp_noprior; do res_a30 "$TIME_GNN"; A+=("$(job "$CTRL" "cafa5ctrl_arch_$v" "")"); done
  res_cpu 128G 08:00:00; A+=("$(job "$CTRL" cafa5ctrl_arch_fuse "")")
  res_cpu 160G 24:00:00; job "$CTRL" cafa5ctrl_arch_report "$(any "${A[@]}")" >/dev/null
fi
# 3. neighbours: on A30s, E34 on a Blackwell (or an A30), report after all
if ! skipped nbr; then
  B=()
  for v in ${NBR_VARIANTS//,/ }; do
    case "$v" in
      gnn_1hop) res_a30 "$TIME_GNN"; B+=("$(job "$CTRL" "cafa5ctrl_nbr_$v" "")") ;;
      gnn_rerank|gnn_rerank_blind|gnn_rerank_shuffle) res_a30 "$TIME_RERANK"; B+=("$(job "$CTRL" "cafa5ctrl_nbr_$v" "")") ;;
      gnn_e34)
        chunk=$E34_CHUNK_A30; [ "$E34_WHERE" = bw ] && chunk=$E34_CHUNK_BW
        res_gpu "$E34_WHERE" "$E34_TIME"; B+=("$(job "$CTRL" cafa5ctrl_nbr_gnn_e34 "" "NBR_TRAIN_ARGS=$chunk")") ;;
      *) echo "unknown neighbour variant $v" >&2; exit 2 ;;
    esac
  done
  res_cpu 160G 24:00:00; job "$CTRL" cafa5ctrl_nbr_report "$(any ${B[@]+"${B[@]}"})" >/dev/null
fi
# 4. explanations (no zero-shot yet): cases -> exact, GNN, stacker refit -> report
if ! skipped explain; then
  CA="" C=()
  if has_step cases; then res_cpu 64G 02:00:00; CA=$(job "$EXT" cafa5ext_explain_cases ""); fi
  if has_step exact; then res_cpu 64G 08:00:00; C+=("$(job "$EXT" cafa5ext_explain_exact "$(ok "$CA")")"); fi
  if has_step gnn; then res_gpu "$EXPL_WHERE" "$EXPL_TIME"; C+=("$(job "$EXT" cafa5ext_explain_gnn "$(ok "$CA")")"); fi
  if has_step stacker; then res_cpu 160G 24:00:00; C+=("$(job "$EXT" cafa5ext_explain_stacker "$(ok "$CA")")"); fi
  if has_step report; then res_cpu 64G 06:00:00; job "$EXT" cafa5ext_explain_report "$(any "$CA" ${C[@]+"${C[@]}"})" >/dev/null; fi
fi
# 5. CPU: zero-shot v2 evaluation with the parent baseline; the extension stacker's held-out scores (for the hybrid)
if ! skipped cpu; then
  res_cpu 160G 06:00:00; job "$EXT" cafa5ext_zs_eval "" >/dev/null
  res_cpu 160G 24:00:00; job "$EXT" cafa5ext_fit_saveoof "" >/dev/null
fi

echo
echo "day 1 run $RUN_ID at commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown) (logs in $LOGDIR):"
if command -v column >/dev/null 2>&1; then column -t -s$'\t' "$JOBS_TSV"; else cat "$JOBS_TSV"; fi
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in $FAKE_SBATCH_LOG"
echo "zero-shot v3 options: $ZS_FOLD_ARGS"
echo "watch: squeue -u \$USER;  results: reports/cafa5ctrl/{arch,neighbours}/REPORT.md, reports/cafa5stack_ext/explain/REPORT.md,"
echo "       reports/cafa5stack_ext/zero_shot/{v2,v3}/ (v3 after its evaluation on day 2)"
echo "day 2 starts when the five cafa5ext_zsv jobs have finished: zero_shot --evaluate --xcal --run-id v3, then submit_day2.sh"
