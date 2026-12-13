#!/usr/bin/env bash
# Every cluster run behind the new paper material (term groups, zero-shot v4 and the explanations) in one
# submission, followed by one CPU job that makes the figures and tables. From the repository root, after git pull:
#
#   scripts/slurm/submit_paper_runs.sh --gres gpu:nvidia_a30:1 --partition gpu
#   scripts/slurm/submit_paper_runs.sh ... --dry-run          # print the job chains only (logs/<run id>*/dry_run_commands.txt)
#
# What is submitted (each part is its own submit script, called with its own run id under this one):
#   zs4        submit_zs4.sh: smoke -> v4, v4f, v4i x 5 folds (GPU) -> eval (also EXPLAIN.md) -> compare with v3
#   graphlets  (only with --with-graphlets; not in the paper) submit_graphlets.sh: orbit counts and BP group associations
#   stacker    cafa5ext_explain_stacker: refits the final stacker models and writes TreeSHAP (and path) attributions
#              (reports/cafa5stack_ext/explain/stacker_contrib.tsv; CPU, 160 GB)
#   gnnplus    cafa5ext_explain_gnn_plus_smoke, then cafa5ext_explain_gnn_plus (GPU): on the saved GNN models, integrated
#              gradients over the STRING channel scores, deletion / insertion curves of IG, GNNExplainer and baselines,
#              and the model-randomisation test (explain_faith); needs the earlier explain run (models, exact/channels.tsv)
#   report     cafa5ext_explain_report (CPU, afterany): REPORT.md, channels_exact.tsv, faithfulness.tsv, sanity.tsv
#   figs       stage_paper_figs.sbatch, after all of the above (afterany, so it draws what it can):
#              export_fig_data.py --only novelty, term_groups.py (depths 4 and 5), fig_where.py (Figure 4a-c),
#              fig_partners.py (Figure 3), fig_explain.py (Figures 4d and 5, Supplementary Figures)
#   attention  (only with --with-attention) submit_cafa5het.sh --variants het_channels_att: retrains the variant with
#              relation attention to save attention.npz. It scores the final ground truth again (logged in
#              reports/cafa5het/final_runs.log), so it is off by default.
#
# options:
#   --gres G / --partition P     GPU request and partition of the zero-shot jobs (default: the site settings)
#   --skip LIST                  any of zs4,graphlets,stacker,gnnplus,report,figs
#   --zs-variants LIST           default v4,v4f,v4i;  --zs-seeds S: seeds of the zero-shot runs (default those of v3)
#   --zs-run R                   zero-shot run the figures use (default v4)
#   --with-graphlets [--scores LIST]   also the graphlet runs (STRING scores, default 700,400)
#   --depth D                    deepest level of the GO landscape, Figure 4d (default 3)
#   --with-attention [--att-partition P --att-gres G]   (e.g. debug and gpu:1 for the Blackwells)
#   --no-smoke                   zero-shot folds do not wait for the smoke run
#
# Afterwards, on the laptop: git pull the figures and tables (paper_cafa5/figures, paper_cafa5/tables, reports/cafa5/fig_data)
# and build the paper; a figure still missing then shows as a box marked "pending".
# run with bash even when started as `sh script` (sh is dash on many systems and cannot read the rest)
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/config.sh"
cd "$ROOT"
STK="" DRY=0 SKIP="" GRES_ARG="" PART_ARG="" ZS_VARIANTS=v4,v4f,v4i ZS_SEEDS="" ZS_RUN=v4 SCORES=700,400 DEPTH=3 WITH_GRAPHLETS=0
WITH_ATT=0 ATT_PART="" ATT_GRES="" NO_SMOKE=0
RUN_ID=paper_$(date +%Y%m%d_%H%M%S)
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --skip) SKIP=$2; shift ;;
    --gres) GRES_ARG=$2; shift ;;
    --partition) PART_ARG=$2; shift ;;
    --zs-variants) ZS_VARIANTS=$2; shift ;;
    --zs-seeds) ZS_SEEDS=$2; shift ;;
    --zs-run) ZS_RUN=$2; shift ;;
    --scores) SCORES=$2; shift ;;
    --depth) DEPTH=$2; shift ;;
    --with-graphlets) WITH_GRAPHLETS=1 ;;
    --with-attention) WITH_ATT=1 ;;
    --att-partition) ATT_PART=$2; shift ;;
    --att-gres) ATT_GRES=$2; shift ;;
    --no-smoke) NO_SMOKE=1 ;;
    --run-id) RUN_ID=$2; shift ;;
    -h|--help) sed -n 2,35p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
skipped() { [[ ",$SKIP," == *",$1,"* ]]; }
DRYF=(); [ "$DRY" != 1 ] || DRYF=(--dry-run)
LOGDIR="logs/$RUN_ID"
. "$HERE/lib.sh"
lib_init "$DRY" 0
job_of() {  # job_of <jobs.tsv> <name>: the job id of a named job of a child submission (empty if absent)
  [ -e "$1" ] && awk -F'\t' -v n="$2" '$1==n {print $2}' "$1" | tail -1 || true
}
WAIT=()

if ! skipped zs4; then
  A=(--run-id "${RUN_ID}_zs4" --variants "$ZS_VARIANTS")
  [ -z "$GRES_ARG" ] || A+=(--gres "$GRES_ARG")
  [ -z "$PART_ARG" ] || A+=(--partition "$PART_ARG")
  [ -z "$ZS_SEEDS" ] || A+=(--seeds "$ZS_SEEDS")
  [ "$NO_SMOKE" != 1 ] || A+=(--no-smoke)
  echo "== zero-shot v4"; "$HERE/submit_zs4.sh" "${A[@]}" ${DRYF[@]+"${DRYF[@]}"}
  j=$(job_of "logs/${RUN_ID}_zs4/jobs.tsv" "${ZS_RUN}_eval"); [ -z "$j" ] || WAIT+=("$j")
fi

if [ "$WITH_GRAPHLETS" = 1 ] && ! skipped graphlets; then
  echo "== graphlets"
  "$HERE/submit_graphlets.sh" --run-id "${RUN_ID}_graphlets" --scores "$SCORES" --depth 4 ${DRYF[@]+"${DRYF[@]}"}
  j=$(job_of "logs/${RUN_ID}_graphlets/jobs.tsv" graphlets_s700); [ -z "$j" ] || WAIT+=("$j")
fi

if ! skipped stacker; then
  echo "== stacker attributions"
  if [ "$DRY" != 1 ] && [ ! -e data_cafa5stack/folds.tsv ] && [ ! -e data_cafa5stack/folds.tsv.gz ]; then
    echo "missing data_cafa5stack/folds.tsv or folds.tsv.gz: the stacker has not run" >&2; exit 1
  fi
  cpu_res "${CPUS_STACK:-16}" "${MEM_STACK:-160G}" "${TIME_EXPLAIN_STACKER:-24:00:00}"
  j=$("$SBATCH_BIN" "${common[@]}" --job-name gobp-explain_stacker --output "$LOGDIR/%x_%j.out" "${R[@]}" \
      "$HERE/stage_cafa5stack_ext.sbatch" cafa5ext_explain_stacker); j=${j%%;*}
  printf '%s\t%s\t%s\t%s\n' explain_stacker "$j" - "$(date -Is)" >> "$JOBS_TSV"; WAIT+=("$j"); STK=$j
fi

sub_ext() {  # sub_ext <name> <stage> <dependency|""> -> job id (resources in R)
  local j
  local -a opts
  opts=("${common[@]}" --job-name "gobp-$1" --output "$LOGDIR/%x_%j.out" "${R[@]}")
  [ -z "$3" ] || opts+=(--dependency "$3")
  j=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_cafa5stack_ext.sbatch" "$2"); j=${j%%;*}
  printf '%s\t%s\t%s\t%s\n' "$1" "$j" "${3:--}" "$(date -Is)" >> "$JOBS_TSV"; echo "$j"
}
gpu_ext() { R=(--gres "${GRES_ARG:-$(gpu_gres)}" --cpus-per-task "$CPUS_GPU" --mem 96G --time "$1"); [ -z "${PART_ARG:-${PARTITION_GPU:-}}" ] || R+=(--partition "${PART_ARG:-$PARTITION_GPU}"); }
GP=""
if ! skipped gnnplus; then
  echo "== GNN channels, faithfulness, sanity"
  if [ "$DRY" != 1 ]; then
    [ -e data_cafa5stack/ext/explain/exact/channels.tsv ] || [ -e data_cafa5stack/ext/explain/exact/channels.tsv.gz ] \
      || echo "warning: data_cafa5stack/ext/explain/exact/channels.tsv missing; run submit_cafa5_explain.sh --skip gnn,zs,stacker,report first" >&2
    ls data_cafa5stack/ext/explain/models/gnn/seed*.pt >/dev/null 2>&1 \
      || echo "warning: no saved GNN models (data_cafa5stack/ext/explain/models/gnn); run the explain gnn stage first" >&2
  fi
  gpu_ext 02:00:00; S=$(sub_ext explain_gnn_plus_smoke cafa5ext_explain_gnn_plus_smoke "")
  gpu_ext 24:00:00; GP=$(sub_ext explain_gnn_plus cafa5ext_explain_gnn_plus "afterok:$S")
  WAIT+=("$GP")
fi
if ! skipped report; then  # waits only for the explanation jobs
  DEP=""; for j in ${STK:-} ${GP:-}; do DEP="${DEP:+$DEP:}$j"; done
  cpu_res 16 64G 06:00:00; RP=$(sub_ext explain_report cafa5ext_explain_report "${DEP:+afterany:$DEP}")
  WAIT+=("$RP")
fi

if [ "$WITH_ATT" = 1 ]; then
  A=(--variants het_channels_att --skip report)
  [ -z "$ATT_PART" ] || A+=(--partition "$ATT_PART")
  [ -z "$ATT_GRES" ] || A+=(--gres "$ATT_GRES")
  echo "== relation attention (scores the final ground truth again)"; "$HERE/submit_cafa5het.sh" "${A[@]}" ${DRYF[@]+"${DRYF[@]}"} \
    || echo "warning: submit_cafa5het.sh ended with an error; check that the attention job was submitted" >&2
fi

if ! skipped figs; then
  echo "== figures"
  DEP=""; for j in ${WAIT[@]+"${WAIT[@]}"}; do DEP="${DEP:+$DEP:}$j"; done
  cpu_res 16 160G 08:00:00
  export FIG_ZS_RUN=$ZS_RUN FIG_DEPTH=$DEPTH
  opts=("${common[@]}" --job-name gobp-paper_figs --output "$LOGDIR/%x_%j.out" "${R[@]}")
  [ -z "$DEP" ] || opts+=(--dependency "afterany:$DEP")
  j=$("$SBATCH_BIN" "${opts[@]}" "$HERE/stage_paper_figs.sbatch"); j=${j%%;*}
  printf '%s\t%s\t%s\t%s\n' paper_figs "$j" "${DEP:+afterany:$DEP}" "$(date -Is)" >> "$JOBS_TSV"
fi

echo
echo "run $RUN_ID: jobs of this script (the parts have their own tables in logs/${RUN_ID}_*/jobs.tsv):"
if command -v column >/dev/null 2>&1; then column -t -s$'\t' "$JOBS_TSV"; else cat "$JOBS_TSV"; fi
[ "$DRY" != 1 ] || echo "dry run: the sbatch calls are in logs/${RUN_ID}*/dry_run_commands.txt"
echo "figures: paper_cafa5/figures/fig_{partners,landscape,handoff,anatomy,ego,winner,faith,channels}.pdf and fig7_where.pdf (log: $LOGDIR/gobp-paper_figs_*.out)"
