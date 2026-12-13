#!/usr/bin/env bash
# The work of each pipeline stage. Called by stage.sbatch inside a job, or by hand on any machine with the environment:
#   bash scripts/slurm/stages.sh <stage> [args]
# Stages: cafa5_repro cafa5_embed cafa5_naive cafa5_mlp cafa5_net cafa5_gnn cafa5_gnn_smoke cafa5_gnn_go cafa5_gnn_go_smoke cafa5_fuse (CAFA5 track, submit_cafa5.sh) setup data embed prepare graph esm structure node2vec domains merged bl_pool oof domains_pool aux_embed prepare_aux bl_aux bl_cpu bl_gpu bl_b5 exp analysis | final_bl final_main final_eval
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
. "$ROOT/scripts/slurm/config.sh"
cd "$ROOT"
PY=${GOBP_PY:-python}
DEV=${DEV:-0}
DEV_FLAG=""; [ "$DEV" = 1 ] && DEV_FLAG="--dev"
stage=${1:?stage name}; shift || true
TEXT_MODELS="minilm"; [ "${WITH_PUBMEDBERT:-0}" = 1 ] && TEXT_MODELS="minilm pubmedbert"

require_test_phase() {  # the stages that read the locked test split refuse to run without a frozen config and a recorded approval
  [ -f reports/frozen_configs.txt ] || { echo "refusing: reports/frozen_configs.txt is missing" >&2; exit 3; }
  [ -f reports/test_unlock_approval.txt ] || { echo "refusing: no recorded approval (reports/test_unlock_approval.txt)" >&2; exit 3; }
  [ ! -f reports/M7_test.md ] || { echo "refusing: reports/M7_test.md exists, the test evaluation is done once" >&2; exit 3; }
  [ "$DEV" != 1 ] || { echo "refusing: a --dev run never touches the test split" >&2; exit 3; }
}
case "$stage" in
  final_*) require_test_phase ;;
esac

main_exp() {  # the main experiment: MAIN_EXP, or a rule fixed in advance (the freeze records the choice):
  # rule = the shortlist rule of gobp.analysis.main_rule, auto = the E29-vs-E11 rule of gobp.analysis.aux_rule
  if [ "$MAIN_EXP" != auto ] && [ "$MAIN_EXP" != rule ]; then echo "$MAIN_EXP"; return; fi
  if [ "$stage" = analysis ] && [ "$MAIN_EXP" = rule ]; then $PY -m gobp.analysis.main_rule $DEV_FLAG
  elif [ "$stage" = analysis ]; then $PY -m gobp.analysis.aux_rule $DEV_FLAG
  else awk -F'\t' '$1 == "main" {print $2}' reports/frozen_configs.tsv; fi
}
gpu_guard() {  # a GPU stage on a node without a visible GPU stops here with a diagnosis instead of a bare torch error
  [ "$DEVICE" = cuda ] || return 0
  if ! $PY scripts/check_gpu.py --quick --min-mem-gb "${GPU_MEM_GB:-0}"; then
    echo "stage $stage (job ${SLURM_JOB_ID:-local} on $(hostname), partition ${SLURM_JOB_PARTITION:-?}) needs a GPU with at least ${GPU_MEM_GB:-0} GB of memory but none is usable." >&2
    echo "  check: the job was submitted with --gres (GRES_GPU='${GRES_GPU:-}', memory request '$(gpu_gres)') on a GPU partition (PARTITION_GPU='${PARTITION_GPU:-}')," >&2
    echo "  that torch is a CUDA build (python scripts/check_gpu.py), and 'nvidia-smi -L' below lists a device:" >&2
    if command -v nvidia-smi > /dev/null; then nvidia-smi -L >&2 || true; else echo "  nvidia-smi is not available on this node" >&2; fi
    exit 4
  fi
}
case "$stage" in
  embed|cafa5_embed|cafa5_mlp|cafa5_gnn|cafa5_gnn_smoke|cafa5_gnn_go|cafa5_gnn_go_smoke|esm|structure|node2vec|aux_embed|bl_aux|bl_gpu|bl_b5|bl_pool|oof|exp|final_oof|final_bl|final_main) gpu_guard ;;
esac

case "$stage" in
  # ---- CAFA5 track (cafa5_plan.md; submit with scripts/slurm/submit_cafa5.sh; data from scripts/cafa5_prep.sh)
  cafa5_repro)  # K1.3: score the released baselines with the harness (CPU); WITH_NAIVE=1 also the released Naive (~29 GB file)
    if [ "${WITH_NAIVE:-0}" = 1 ]; then $PY -m cafa5.reproduce --threads "${EVAL_THREADS:-8}" --with-naive
    else $PY -m cafa5.reproduce --threads "${EVAL_THREADS:-8}"; fi ;;
  cafa5_embed)  # K1.4 (GPU): ProtT5 of the training + target proteins, resumable; Swiss-Prot vectors from SPROT if the file exists
    SPROT=${SPROT:-$GOBP_DATA/raw/prott5/current/per-protein_uniprot_sprot.h5}
    sp_args=(); [ -f "$SPROT" ] && sp_args=(--sprot "$SPROT")
    $PY -m cafa5.embed --device "$DEVICE" ${sp_args[@]+"${sp_args[@]}"} ;;
  cafa5_mlp)    # K2-lite (GPU): ProtT5 + taxon MLP per aspect, 3 seeds, scored once on the final ground truth (logged)
    $PY -m cafa5.mlp --device "$DEVICE" --seeds 3 --threads "${EVAL_THREADS:-8}" ;;
  cafa5_net)    # K3-lite (CPU): STRING label-propagation component (E45c, E47r, E38b ideas), 3 variants scored once; needs cafa5_string.sh
    $PY -m cafa5.net --threads "${EVAL_THREADS:-8}" ;;
  cafa5_gnn)    # K3 (GPU): the GNN on the STRING graph (E45c, E47r, E38b ideas), scored once; needs cafa5_embed + cafa5_string.sh
    $PY -m cafa5.gnn --device "$DEVICE" --seeds "${GNN_SEEDS:-3}" --threads "${EVAL_THREADS:-8}" ;;
  cafa5_gnn_go)   # K3b (GPU): the GNN with GO term nodes + protein-GO link prediction (cafa5.gnn_go), scored once
    $PY -m cafa5.gnn_go --device "$DEVICE" --seeds "${GNN_SEEDS:-3}" --threads "${EVAL_THREADS:-8}" ;;
  cafa5_gnn_go_smoke)  # minutes on a GPU: the same on ~5000 proteins of one species, 2 epochs, nothing scored or logged
    $PY -m cafa5.gnn_go --smoke --device "$DEVICE" ;;
  cafa5_gnn_smoke)  # minutes on a GPU: the GNN on ~5000 proteins of one species, 2 epochs, nothing scored or logged
    $PY -m cafa5.gnn --smoke --device "$DEVICE" ;;
  cafa5_fuse)   # K2 (CPU): MLP + the released baselines (fixed unweighted mean), results table next to the leaderboard
    $PY -m cafa5.fuse --threads "${EVAL_THREADS:-8}" ;;
  cafa5_naive)  # K1.3b (CPU): our Naive vs the released one
    $PY -m cafa5.naive --threads "${EVAL_THREADS:-8}" ;;

  setup)
    bash scripts/setup_env.sh ;;

  data)
    if [ -n "${DATA_TAR:-}" ]; then
      echo "unpacking $DATA_TAR into $ROOT"; tar xzf "$DATA_TAR" -C "$ROOT"
    else
      # every group separately: one invocation may not fetch more than 2 GB without --yes
      for g in labels timeline sequences networks fallback embeddings; do $PY -m gobp.download --only "$g"; done
      # the term-text model (MiniLM; PubMedBERT only for the optional E15_pubmedbert ablation, WITH_PUBMEDBERT=1) via the
      # sentence-transformers package into data/raw/hf, so that the prepare job works on nodes without internet
      $PY -m gobp.features.term --fetch-only --text-model $TEXT_MODELS \
        || echo "warning: could not fetch the text models (no internet here?): prepare reuses processed/term_text_*.npy if present, else it fails for MiniLM"
      # the ESM-2 weights for E18/E18b, likewise cached for the GPU node
      if [ "$WITH_ESM" = 1 ]; then $PY -m gobp.features.esm_hpc --fetch-only; fi
      # the ProstT5 weights of Foldseek for the structure stage (Phase 3.3), cached for the GPU node
      if [ "$WITH_STRUCTURE" = 1 ]; then $PY -m gobp.graph.structure --fetch-only || echo "warning: ProstT5 weights not fetched: E42* will fail"; fi
      # Pfam HMMs, clans and pfam2go of both vintages for the domains stage (WP8, about 0.6 GB)
      if [ "$WITH_DOMAINS" = 1 ]; then $PY -m gobp.download --only domains || echo "warning: domain sources not fetched: E33* and B4d will fail"; fi
      # the ProtT5 weights for the proteins UniProt has no embedding for (stage embed: fly; aux_embed: S. pombe), cached for the GPU node
      $PY -m gobp.features.protein --fetch-only
      # the training-only organisms (WP6): raw labels, proteomes, STRING, ProtT5 files
      if [ "$WITH_AUX" = 1 ]; then $PY -m gobp.download --only aux; fi
    fi ;;

  embed)    # GPU: the protein index and ProtT5 for the core proteins UniProt has no embedding file for (fly: ~70% of its
            # proteome; the Swiss-Prot file covers the rest). Resumable in blocks; prepare keeps what it computed.
    $PY -m gobp.proteins
    if [ "$DEV" = 1 ]; then echo "dev miniature: no local embedding (the missing proteins keep a zero vector and the missing flag)"
    else $PY -m gobp.features.protein --compute-missing --device "$DEVICE"; fi ;;

  prepare)  # M1-M4 and the split variants; CPU only
    # labels of species read from the all-species GAF (`all:<n>` in data.yaml) and the same-day source check need the
    # pool sources, fetched beforehand by scripts/fetch_pool_sources.sh
    if grep -q '"all:' configs/data.yaml; then $PY -m gobp.download --only merged --check-only; fi
    $PY -m gobp.ontology
    $PY -m gobp.proteins
    $PY -m gobp.annotations
    $PY -m gobp.splits
    $PY -m gobp.ia
    $PY -m gobp.features.protein
    $PY -m gobp.features.term --text-model $TEXT_MODELS  # + pubmedbert only with WITH_PUBMEDBERT=1 (E15_pubmedbert)
    $PY -m gobp.graph.homology --threads "${SLURM_CPUS_PER_TASK:-8}"
    $PY -m gobp.graph.build
    $PY -m gobp.graph.transfer   # WP7 E30: interaction partners of similar proteins in other species
    $PY -m gobp.graph.stats
    $PY -m gobp.noncircular
    # unpublished-annotation ground truth (PMID dates from NCBI; cached in data/interim/pmid_dates.parquet). Needs internet once;
    # without it the _pub categories are skipped and the reports say so.
    $PY -m gobp.unpublished --split val || echo "warning: no *_pub files for val (no internet and no PMID date cache)"
    $PY -m gobp.splits --variant cafa_full exp_strict exp_noexpr_nohtp no_upstream ;;

  graph)    # CPU: only the graph step of prepare (both vintages, then transfer and stats); for a graph built before a relation was
            # added to graph.yaml (e.g. gi_profile / ppi_profile, E47): the raw cache is incomplete, so the missing relations are built
    $PY -m gobp.graph.build
    $PY -m gobp.graph.transfer
    $PY -m gobp.graph.stats ;;

  esm)      # ESM-2 embeddings (E18, E18b); resumable in blocks, needs the protein index from prepare
    $PY -m gobp.features.esm_hpc --device "$DEVICE" ;;
  structure)  # Phase 3.3: ProstT5 3Di + Foldseek all-vs-all -> structure / structure_remote edges in both edge folders (E42*)
    $PY -m gobp.graph.structure --device "$DEVICE" --threads "${SLURM_CPUS_PER_TASK:-8}" ;;
  node2vec)   # Phase 3.4: node2vec embeddings of both splits' interaction networks, then baselines B8 / B8s (E43)
    $PY -m gobp.features.node2vec --split all --device "$DEVICE"
    $PY -m gobp.models.baselines --only B8 B8s --device "$DEVICE" $DEV_FLAG ;;

  merged)   # plan_next.md part B, CPU: pool labels of both split starts (all-species GOA streamed), pool ProtT5 and FASTA,
            # then MMseqs2 of the core proteins against the pool (B1m)
    # the pool tables, once built, need neither the 32 GB of GAF nor a download (delete the GAFs if space is short)
    if [ -f "$GOBP_DATA/processed/proteins_pool.parquet" ] && [ -f "$GOBP_DATA/interim/pool_ann_dev.parquet" ] \
       && [ -f "$GOBP_DATA/interim/pool_ann_t0.parquet" ]; then
      echo "pool tables exist: download and GAF parsing skipped (delete processed/proteins_pool.parquet to rebuild)"
    else
      # the 32 GB of pool sources are fetched beforehand by scripts/fetch_pool_sources.sh (resumable), never here
      $PY -m gobp.download --only merged --check-only
      $PY -m gobp.merged
    fi
    $PY -m gobp.merged --search --threads "${SLURM_CPUS_PER_TASK:-8}" ;;

  bl_pool)  # the baselines trained with the merged pool (B4m / B5m on the GPU); the pool bar for H1
    $PY -m gobp.models.baselines --only B0m B1m B2m B4m B6m --device "$DEVICE" $DEV_FLAG
    if [ "$DEV" = 1 ]; then $PY -m gobp.models.baselines --only B5m --device "$DEVICE" --dev
    else $PY -m gobp.models.baselines --only B5m --device "$DEVICE" --d-term 256 --term-cache 1; fi ;;

  domains_pool)  # part B, CPU, long: Pfam hmmsearch over the pool's sequences + the pooled hetero tables (E33cm, B4dm)
    "$PY" -c "import pyhmmer" 2>/dev/null || { echo "pyhmmer is missing in the job environment ($(command -v "$PY"))" >&2; exit 5; }
    $PY -m gobp.download --only domains
    $PY -m gobp.domains --pool --threads "${SLURM_CPUS_PER_TASK:-8}" ;;

  oof)      # E36, GPU: out-of-fold B4m scores (5 homology-grouped folds, pool labels) as GNN node features;
            # E40* (Phase 3.2): similarity edges core -> pool proteins
    $PY -m gobp.models.oof --split val --device "$DEVICE"
    $PY -m gobp.graph.pool_edges --split val --device "$DEVICE" ;;

  domains)  # WP8, CPU, long: Pfam hmmsearch (both vintages) + the heterogeneous graph tables of E33* / B4d
    "$PY" -c "import pyhmmer" 2>/dev/null || { echo "pyhmmer is missing in the job environment ($(command -v "$PY"), $("$PY" --version 2>&1)):" \
      "install it there: python -m pip install pyhmmer (the jobs use ENV_NAME / ACTIVATE_CMD of site.env, not the shell you submit from)" >&2; exit 5; }
    $PY -m gobp.download --only domains   # no-op when the data stage fetched them
    $PY -m gobp.domains --threads "${SLURM_CPUS_PER_TASK:-8}" ;;

  aux_embed) # WP6, GPU: training-only proteins, their labels at both split starts, ProtT5 for the proteins without a UniProt file
    $PY -m gobp.aux_species
    $PY -m gobp.features.protein --aux --compute-missing --device "$DEVICE" ;;

  prepare_aux) # WP6, CPU, long: joint graph over the core and training-only proteins (both vintages; MMseqs2 over ~120k proteins)
    $PY -m gobp.graph.aux_graph --threads "${SLURM_CPUS_PER_TASK:-8}"
    $PY -m gobp.graph.transfer --aux-tag "" ;;

  bl_aux)   # WP6, GPU: B4a / B5a, the baselines trained with the training-only organisms' labels (the fair bar for E29)
    $PY -m gobp.models.baselines --only B4a --device "$DEVICE" $DEV_FLAG
    if [ "$DEV" = 1 ]; then $PY -m gobp.models.baselines --only B5a --device "$DEVICE" --dev
    else $PY -m gobp.models.baselines --only B5a --device "$DEVICE" --d-term 256 --term-cache 1; fi ;;

  bl_cpu)   # baselines without a neural network
    $PY -m gobp.models.baselines --only B0 B1 B2 B3 B7 $DEV_FLAG ;;

  bl_gpu)   # B4 (linear head), B6 (B4 + Correct & Smooth), B9 (DeepGOZero-style ELEmbeddings head)
    $PY -m gobp.models.baselines --only B4 B6 B9 --device "$DEVICE" $DEV_FLAG ;;

  bl_b5)    # B5 at the plan's size: d = 256, term encoder recomputed every step (needs a GPU)
    if [ "$DEV" = 1 ]; then $PY -m gobp.models.baselines --only B5 --device "$DEVICE" --dev
    else $PY -m gobp.models.baselines --only B5 --device "$DEVICE" --d-term 256 --term-cache 1; fi ;;

  exp)      # one line of the experiment matrix per array task
    jobs=${1:?jobs file}
    line=$(grep -v '^#' "$jobs" | sed -n "${SLURM_ARRAY_TASK_ID:?array task id}p")
    echo "running: $line"; eval "$line" ;;

  analysis) # validation reports, hypothesis scorecard, freeze, publication assets, C3 package
    $PY -m gobp.train --rebuild-experiments $DEV_FLAG   # the run index from runs/*/metrics.json (freeze and final read it)
    $PY -m gobp.analysis.m1_report
    if [ "$DEV" != 1 ]; then $PY -m gobp.analysis.m5_report; fi
    $PY -m gobp.analysis.m6_report $DEV_FLAG
    # E32 (WP7): re-score the finished validation runs with interaction networks hidden (no retraining, CPU)
    $PY -m gobp.hidenet $DEV_FLAG --device cpu || echo "warning: no hidden-network scores (see the output above)"
    $PY -m gobp.analysis.m7_report $DEV_FLAG
    # plan_next.md A4-A8: leakage check (B3 on the later graph), training curves, selection-rule ranking
    $PY -m gobp.analysis.step0 $DEV_FLAG || echo "warning: no Step 0 note (see the output above)"
    if [ -f reports/final_runs.log ] && [ "$DEV" != 1 ]; then
      echo "reports/final_runs.log exists: the test set was already touched, not re-freezing"
    else
      $PY -m gobp.freeze --main "$(main_exp)" --force $DEV_FLAG
    fi
    $PY -m gobp.timeline $DEV_FLAG || echo "warning: no score-over-time table (intermediate annotation tables missing?)"
    GOBP_DEV=$DEV $PY -m gobp.analysis.registry
    bash scripts/slurm/c3_package.sh ;;

  final_bl)   # frozen baselines on the test split (5 seeds); predictions only
    $PY -m gobp.models.baselines --split test --frozen reports/frozen_baselines.json --device "$DEVICE" --seeds 5 ;;

  final_oof)  # E36 as the frozen main model: its out-of-fold B4m features on the test split (fixed epochs from val)
    if $PY -m gobp.models.oof --needed-by "$(main_exp)"; then $PY -m gobp.models.oof --split test --device "$DEVICE"
    else echo "the frozen main model $(main_exp) uses no out-of-fold features: nothing to do"; fi
    if $PY -c "import sys; from gobp.merged import POOL_PARQUET; sys.exit(not POOL_PARQUET.exists())"; then
      $PY -m gobp.graph.pool_edges --split test --device "$DEVICE"   # E40* (Phase 3.2) on the test graph
    fi ;;

  final_main) # one seed of the frozen main configuration on the test snapshot (array 0-4)
    $PY -m gobp.train --exp "$(main_exp)" --split test --seed "${SLURM_ARRAY_TASK_ID:?array task id}" \
        --device "$DEVICE" --no-mlflow ;;

  final_eval) # the single evaluation on the locked test split
    hash=$(grep -v '^#' reports/frozen_configs.txt | head -1 | awk '{print $1}')
    $PY -m gobp.final --split test --final --config-hash "$hash" --cafaeval
    $PY -m gobp.analysis.registry --split test --final --config-hash "$hash" ;;

  *) echo "unknown stage: $stage" >&2; exit 2 ;;
esac
