# Sourced inside every job (and by the submit scripts): modules, python environment, thread settings.
. "$(dirname "${BASH_SOURCE[0]}")/config.sh"
if [ -z "${SKIP_ENV_ACTIVATION:-}" ]; then
  if command -v module >/dev/null 2>&1; then for m in ${MODULES:-}; do module load "$m"; done; fi
  if [ -n "${ACTIVATE_CMD:-}" ]; then
    eval "$ACTIVATE_CMD"
  else
    [ -n "${CONDA_SH:-}" ] && . "$CONDA_SH"
    if command -v conda >/dev/null 2>&1; then
      eval "$(conda shell.bash hook)"
      conda activate "$ENV_NAME" || echo "WARNING: conda activate $ENV_NAME failed in this job" >&2
    else  # without this warning the job silently runs the node's default python
      echo "WARNING: conda is not on PATH in this job, ENV_NAME=$ENV_NAME was NOT activated; python is $(command -v python)." \
        "Set CONDA_SH or MODULES in site.env, or ACTIVATE_CMD=\"export PATH=<env>/bin:\$PATH\"" >&2
    fi
  fi
fi
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1
# fewer out-of-memory failures from fragmentation on 24 GB cards (day-1 zero-shot jobs had 2-2.5 GB reserved but unusable);
# changes no result
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# Hugging Face downloads over plain HTTP: the hf_xet backend panicked on the PubMedBERT weights (data log of 2026-10-21)
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
cd "$ROOT"
