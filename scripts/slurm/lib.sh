# Shared by submit_pipeline.sh and submit_final.sh: resource helpers, the submit function and the test-phase submission.
# Expects: HERE ROOT LOGDIR DRY RUN_ID (and the settings from config.sh) before submit/phase functions are used.

lib_init() {  # lib_init <dry 0|1> <dev 0|1>: sbatch binary, log folder, common options
  DRY=$1; DEV=${2:-0}
  mkdir -p "$LOGDIR"
  JOBS_TSV="$LOGDIR/jobs.tsv"; printf 'stage\tjob_id\tdependency\tsubmitted_at\n' > "$JOBS_TSV"
  if [ "$DRY" = 1 ]; then
    SBATCH_BIN="$HERE/fake_sbatch.sh"; export FAKE_SBATCH_LOG="$LOGDIR/dry_run_commands.txt"; : > "$FAKE_SBATCH_LOG"
    export FAKE_SBATCH_STATE="$LOGDIR/.fake_counter"; rm -f "$FAKE_SBATCH_STATE"
  else
    SBATCH_BIN=${SBATCH:-sbatch}
  fi
  common=(--parsable --export "ALL,ROOT=$ROOT,DEV=$DEV,RUN_ID=$RUN_ID")
  if [ -n "${ACCOUNT:-}" ]; then common+=(--account "$ACCOUNT"); fi
  if [ -n "${QOS:-}" ]; then common+=(--qos "$QOS"); fi
}

cpu_res() {
  R=(--cpus-per-task "$1" --mem "$2" --time "$3")
  if [ -n "${PARTITION_CPU:-}" ]; then R+=(--partition "$PARTITION_CPU"); fi
}
gpu_res() {
  R=(--gres "$(gpu_gres)" --cpus-per-task "$CPUS_GPU" --mem "$MEM_GPU" --time "$1")
  if [ "${GPU_MEM_GB:-0}" -gt 0 ] && [ -n "${GPU_MEM_CONSTRAINT:-}" ]; then R+=(--constraint "$GPU_MEM_CONSTRAINT"); fi
  if [ -n "${PARTITION_GPU:-}" ]; then R+=(--partition "$PARTITION_GPU"); fi
}

submit() {  # submit <stage> <dependency|""> <array|""> -- <stage args>   (resources in R; extra sbatch options in X)
  local stage=$1 dep=$2 array=$3; shift 4
  local opts=("${common[@]}" --job-name "gobp-$stage" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  if [ "${#X[@]}" -gt 0 ]; then opts+=("${X[@]}"); fi
  if [ -n "$dep" ]; then opts+=(--dependency "$dep"); fi
  if [ -n "$array" ]; then opts+=(--array "$array" --output "$LOGDIR/%x_%A_%a.out"); fi
  local jid; jid=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage.sbatch" "$stage" "$@")
  jid=${jid%%;*}
  printf '%s\t%s\t%s\t%s\n' "$stage" "$jid" "${dep:--}" "$(date -Is)" >> "$JOBS_TSV"
  echo "$jid"
}

record_approval() {  # record_approval <note>: the stages of the test phase refuse to run without this file
  if [ "$DRY" = 1 ]; then return 0; fi
  mkdir -p "$ROOT/reports"
  { echo "test split unlock approved: $(date -Is) by ${USER:-unknown}@$(hostname) ($1)"
    echo "frozen configs at that time:"; cat "$ROOT/reports/frozen_configs.txt" 2>/dev/null || echo "(not frozen yet: the analysis job freezes them)"
  } >> "$ROOT/reports/test_unlock_approval.txt"
}

submit_test_phase() {  # submit_test_phase <dependency|"">: frozen baselines + frozen main model (array 0-4) -> single evaluation
  local dep=$1 fb fm fo
  X=(--kill-on-invalid-dep=yes)   # if the analysis / freeze fails the test jobs are cancelled, not left pending forever
  gpu_res "$TIME_BASE"; fb=$(submit final_bl "$dep" "" --)
  gpu_res "$TIME_BASE"; fo=$(submit final_oof "$dep" "" --)   # a no-op unless the frozen main model is E36 / E36b
  gpu_res "$TIME_EXP";  fm=$(submit final_main "${dep:+$dep,}afterok:$fo" "0-4%5" --)
  cpu_res "$CPUS_CPU" "$MEM_CPU" "$TIME_CPU"; submit final_eval "afterok:$fb:$fm" "" -- > /dev/null
  X=()
}
