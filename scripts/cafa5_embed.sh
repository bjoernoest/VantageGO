#!/usr/bin/env bash
# CAFA5 K1.4: ProtT5 embeddings of the training + target proteins (data_cafa5/processed/x_prott5.npy). Resumable: if the job
# hits the time limit, submit it again and it continues from the last checkpoint.
#   sbatch scripts/cafa5_embed.sh                    # needs a GPU; add your site's --partition / --gres options if required
#   LIMIT=200 bash scripts/cafa5_embed.sh            # smoke test on a GPU node: embeds 200 proteins only
#   SPROT=/path/per-protein_uniprot_sprot.h5 sbatch scripts/cafa5_embed.sh   # Swiss-Prot vectors are taken from this file
#SBATCH --job-name=cafa5-embed
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/cafa5_embed_%j.out
set -eo pipefail
ROOT=${ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}
cd "$ROOT"
if [ -f scripts/slurm/env.sh ]; then set +u; . scripts/slurm/env.sh; set -u; fi
PY=${GOBP_PY:-python}
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}" HF_HUB_DISABLE_XET=1
mkdir -p logs
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no GPU visible: request one (--gres=gpu:1)'; print(torch.cuda.get_device_name(0))"
# default Swiss-Prot file: the one the main pipeline already downloaded, if present
SPROT=${SPROT:-$ROOT/data/raw/prott5/current/per-protein_uniprot_sprot.h5}
ARGS=(--device cuda)
[ -f "$SPROT" ] && ARGS+=(--sprot "$SPROT")
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")
"$PY" -m cafa5.embed "${ARGS[@]}"
