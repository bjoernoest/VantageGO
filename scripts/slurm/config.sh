# Sourced by every script in this folder: site settings with defaults.
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
[ -f "$ROOT/scripts/slurm/site.env" ] && . "$ROOT/scripts/slurm/site.env"
: "${ENV_NAME:=gobp}"
: "${GRES_GPU:=gpu:1}"
# GPU memory every GPU job must get (GB; 0 = do not request any). Plain Slurm has no memory flag, so it is requested the way
# the site offers it: as an extra gres "<GPU_MEM_GRES>:<n>G" (e.g. GPU_MEM_GRES=gpumem -> --gres=gpu:1,gpumem:24G), and/or as a
# --constraint expression (GPU_MEM_CONSTRAINT), or by naming the card in GRES_GPU (gpu:a5000:1). None is on by default because
# the names differ per cluster (an unknown gres makes sbatch fail: "invalid generic resource"); scripts/slurm/probe_gpu.sh shows
# what the site offers. Whatever is requested, every GPU stage checks at run time that the visible card has at least GPU_MEM_GB of
# memory (stages.sh gpu_guard) and stops with exit code 4 otherwise.
: "${GPU_MEM_GB:=24}" "${GPU_MEM_GRES=}" "${GPU_MEM_CONSTRAINT:=}"
gpu_gres() {  # the --gres value of a GPU job: GRES_GPU plus the memory request
  local g=$GRES_GPU
  if [ "${GPU_MEM_GB:-0}" -gt 0 ] && [ -n "$GPU_MEM_GRES" ]; then g="$g,$GPU_MEM_GRES:${GPU_MEM_GB}G"; fi
  printf '%s' "$g"
}
: "${DEVICE:=cuda}"
: "${MAIN_EXP:=rule}"   # rule = gobp.analysis.main_rule (DECISIONS.md 2026-11-15); auto = E29-vs-E11 rule; or an experiment id
: "${ARRAY_CONCURRENCY:=4}"
: "${WITH_ESM:=0}"
: "${WITH_PUBMEDBERT:=0}"  # 1 = also the PubMedBERT term-text ablation E15_pubmedbert (downloads ~0.4 GB of model weights)
: "${WITH_DOMAINS:=1}"   # 1 = Pfam domains + MF/CC terms (WP8): stage domains, E33/E33b-d, B4d (E33a needs nothing extra)
: "${WITH_POOL:=0}"   # 1 = merged annotation pool (plan_next.md part B): stages merged, bl_pool (B0m-B6m); ~32 GB of GAF streamed
: "${WITH_AUX:=0}"   # 1 = training-only organisms (S. pombe, E. coli): stages aux_embed, prepare_aux, bl_aux, E29*
: "${WITH_STRUCTURE:=0}"   # 1 = ProstT5 + Foldseek structural edges (Phase 3.3): stage structure, E42 / E42r; needs foldseek >= 9
: "${WITH_NODE2VEC:=1}"   # 1 = node2vec embeddings (Phase 3.4): stage node2vec, baselines B8 / B8s, E43
: "${TIME_STRUCTURE:=12:00:00}" "${TIME_NODE2VEC:=06:00:00}"
: "${TORCH_INDEX:=https://download.pytorch.org/whl/cu121}"
: "${CPUS_PREP:=16}" "${MEM_PREP:=64G}" "${TIME_PREP:=12:00:00}"
: "${CPUS_GPU:=8}"   "${MEM_GPU:=48G}"  "${TIME_BASE:=48:00:00}" "${TIME_EXP:=24:00:00}" "${TIME_ESM:=06:00:00}" "${TIME_EMBED:=12:00:00}" "${TIME_AUX_EMBED:=12:00:00}" "${TIME_AUX:=24:00:00}" "${TIME_DOMAINS:=24:00:00}" "${TIME_MERGED:=12:00:00}"
: "${CPUS_CPU:=8}"   "${MEM_CPU:=32G}"  "${TIME_CPU:=12:00:00}"
: "${GOBP_DATA:=$ROOT/data}"
# zero-shot v3 (CAFA5STACK_EXT_RUN.md 3.7.2): the folds (submit_day1.sh) and the final training (submit_day2.sh) use this string
: "${ZS_V3_ARGS:=--run-id v3 --prior-mode capped --unseen-sim 0.2 --term-mask 0 --text-mode rich --text-source sentence-transformers --seeds 0,1,2}"
# The package lives in <repo>/src. Put it on the path so the pipeline works without `pip install -e .` and is not shadowed by a
# directory called gobp/ in the working directory (an empty gobp/ folder, or the project folder itself, would otherwise be
# imported as an empty namespace package: "No module named gobp.matrix").
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export ROOT GOBP_DATA
if [ -n "${GOBP_TEXT_MODELS_DIR:-}" ]; then export GOBP_TEXT_MODELS_DIR; fi  # folder with downloaded sentence-transformers models
