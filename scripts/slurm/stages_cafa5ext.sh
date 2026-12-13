#!/usr/bin/env bash
# The work of each K5 stage (stages.sh, with the CAFA5 and thesis stages, stays untouched). Every stage that produces a result
# runs its checks first or last (python -m cafa5ext.checks); a failed check fails the job and stops what depends on it.
#   bash scripts/slurm/stages_cafa5ext.sh <cafa5ext_interpro|cafa5ext_graph|cafa5ext_homologs|cafa5ext_dgg_all|cafa5ext_dgg_clean|
#                                          cafa5ext_dgg_gcn0|cafa5ext_dgz|cafa5ext_ipr_mlp|cafa5ext_gnn_att|cafa5ext_compare>
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
. "$ROOT/scripts/slurm/config.sh"
cd "$ROOT"
PY=${GOBP_PY:-python}
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
stage=${1:?stage name}; shift || true
case "$stage" in cafa5ext_dgg_*|cafa5ext_dgz|cafa5ext_ipr_mlp|cafa5ext_gnn_att)
  [ "$DEVICE" != cuda ] || $PY scripts/check_gpu.py --quick --min-mem-gb "${GPU_MEM_GB:-0}" || { echo "stage $stage needs a usable GPU" >&2; exit 4; } ;;
esac
THREADS=${SLURM_CPUS_PER_TASK:-16}
case "$stage" in
  cafa5ext_interpro)
    $PY -m cafa5ext.checks download
    $PY -m cafa5ext.interpro build
    $PY -m cafa5ext.checks interpro ;;
  cafa5ext_graph)
    $PY -m cafa5ext.checks inputs
    $PY -m cafa5ext.dgg --variant all --graph-only
    $PY -m cafa5ext.dgg --variant clean --graph-only
    $PY -m cafa5ext.checks graph ;;
  cafa5ext_homologs)
    $PY -m cafa5ext.homologs --variant all --threads "$THREADS"
    $PY -m cafa5ext.homologs --variant clean --threads "$THREADS" ;;
  cafa5ext_dgg_all)   $PY -m cafa5ext.dgg --variant all --device "$DEVICE" --seeds "${DGG_SEEDS:-3}" --threads "$THREADS" ;;
  cafa5ext_dgg_clean) $PY -m cafa5ext.dgg --variant clean --device "$DEVICE" --seeds "${DGG_SEEDS:-3}" --threads "$THREADS" ;;
  cafa5ext_dgg_gcn0)  $PY -m cafa5ext.dgg --variant all --num-gcn 0 --device "$DEVICE" --seeds "${DGG_SEEDS:-3}" --threads "$THREADS" ;;
  cafa5ext_dgz)       $PY -m cafa5ext.dgz --device "$DEVICE" --seeds "${DGZ_SEEDS:-3}" --threads "$THREADS" --el-every "${EL_EVERY:-1}" ${GO_NORM:+--go-norm "$GO_NORM"} ;;
  cafa5ext_ipr_mlp)   $PY -m cafa5ext.dgz --el-weight 0 --device "$DEVICE" --seeds "${DGZ_SEEDS:-3}" --threads "$THREADS" ;;
  cafa5ext_gnn_att)
    # runs the frozen cafa5.gnn pipeline with the attention + concat + gate network: needs the frozen track's embeddings and STRING files
    [ -e data_cafa5/processed/x_prott5.npy ] || { echo "no ProtT5 embeddings: run the frozen track's cafa5_embed first" >&2; exit 1; }
    ls data_cafa5/raw/string/v11.5/*.protein.links.detailed.v11.5.txt.gz >/dev/null 2>&1 || { echo "no STRING files: run scripts/cafa5_string.sh first" >&2; exit 1; }
    $PY -m cafa5ext.gnn_att --device "$DEVICE" --seeds "${GNN_SEEDS:-3}" --threads "$THREADS" ;;
  cafa5ext_compare)   $PY -m cafa5ext.compare ;;
  *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
