#!/usr/bin/env bash
# The work of each K7 stage (controls of the referee report, CAFA5CTRL_RUN.md); the CAFA5, K5, K4 and thesis stages are untouched.
#   bash scripts/slurm/stages_cafa5ctrl.sh <cafa5ctrl_graphs | cafa5ctrl_smoke | cafa5ctrl_gnn_<variant> | cafa5ctrl_mlp_ref |
#                                          cafa5ctrl_esm_embed | cafa5ctrl_esm_mlp | cafa5ctrl_esm_gnn | cafa5ctrl_review |
#                                          cafa5ctrl_arch_smoke | cafa5ctrl_arch_<variant> | cafa5ctrl_arch_fuse | cafa5ctrl_arch_report |
#                                          cafa5ctrl_nbr_smoke | cafa5ctrl_nbr_<variant> | cafa5ctrl_nbr_report |
#                                          cafa5ctrl_het_orthologs | cafa5ctrl_het_smoke | cafa5ctrl_het_<variant> | cafa5ctrl_het_fuse |
#                                          cafa5ctrl_het_report>
# arch variant (cafa5ctrl.arch): mlp_prior joint_mlp joint_res0 joint_mlp_noprior.
# nbr variant (cafa5ctrl.neighbours): gnn_1hop gnn_e34 gnn_rerank gnn_rerank_blind gnn_rerank_shuffle.
# het variant (cafa5ctrl.hetero): h_none h_string h_ortholog h_interpro h_annotation h_all h_all_no_<edge type>.
# variant: ref empty rewired clean randrm noprof nolabel. Every GNN / MLP stage and cafa5ctrl_review read the final ground truth once and
# append a line to reports/cafa5ctrl/final_runs.log.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
. "$ROOT/scripts/slurm/config.sh"
cd "$ROOT"
PY=${GOBP_PY:-python}
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
stage=${1:?stage name}; shift || true
case "$stage" in cafa5ctrl_gnn_*|cafa5ctrl_mlp_ref|cafa5ctrl_smoke|cafa5ctrl_esm_*|cafa5ctrl_arch_smoke|cafa5ctrl_arch_mlp_*|cafa5ctrl_arch_joint_*|cafa5ctrl_nbr_smoke|cafa5ctrl_nbr_gnn_*|cafa5ctrl_het_smoke|cafa5ctrl_het_h_*)
  if [ "$DEVICE" = cuda ] && [ -e scripts/check_gpu.py ]; then
    $PY scripts/check_gpu.py --quick --min-mem-gb "${GPU_MEM_GB:-0}" || { echo "stage $stage needs a usable GPU" >&2; exit 4; }
  fi ;;
esac
THREADS=${SLURM_CPUS_PER_TASK:-16}
SEEDS=${GNN_SEEDS:-3}
case "$stage" in
  cafa5ctrl_graphs) $PY -m cafa5ctrl.graphs --summary ;;
  cafa5ctrl_smoke)
    for v in ref empty rewired clean randrm noprof nolabel; do
      echo "== smoke: $v"; $PY -m cafa5ctrl.gnn_ctrl --variant "$v" --smoke --device "$DEVICE"
    done ;;
  cafa5ctrl_gnn_*)
    v=${stage#cafa5ctrl_gnn_}; keep=()
    case "$v" in ref|empty) keep=(--keep-seeds) ;; esac   # per-seed files for the seed spread (S4) of the two models it is about
    $PY -m cafa5ctrl.gnn_ctrl --variant "$v" ${keep[@]+"${keep[@]}"} --device "$DEVICE" --seeds "$SEEDS" --threads "$THREADS" ;;
  cafa5ctrl_mlp_ref) $PY -m cafa5ctrl.mlp_ctrl --device "$DEVICE" --seeds "${MLP_SEEDS:-3}" --threads "$THREADS" ;;
  cafa5ctrl_esm_embed) HF_HUB_OFFLINE=1 $PY -m cafa5ctrl.esm embed --device "$DEVICE" ;;
  cafa5ctrl_esm_mlp) $PY -m cafa5ctrl.mlp_ctrl --embedding esm2 --device "$DEVICE" --seeds "${MLP_SEEDS:-3}" --threads "$THREADS" ;;
  cafa5ctrl_esm_gnn) $PY -m cafa5ctrl.gnn_ctrl --variant ref --embedding esm2 --device "$DEVICE" --seeds "$SEEDS" --threads "$THREADS" ;;
  cafa5ctrl_review) $PY paper_cafa5/paper_review.py --run heavy ${REVIEW_ARGS:-} ;;
  cafa5ctrl_arch_smoke)
    for v in joint_mlp joint_res0 joint_mlp_noprior; do
      echo "== smoke: $v"; $PY -m cafa5ctrl.arch train --variant "$v" --smoke --device "$DEVICE"
    done ;;
  cafa5ctrl_arch_fuse) $PY -m cafa5ctrl.arch fuse --threads "$THREADS" ;;
  cafa5ctrl_arch_report) $PY -m cafa5ctrl.arch report ${ARCH_REPORT_ARGS:-} ;;
  cafa5ctrl_arch_*)
    v=${stage#cafa5ctrl_arch_}
    $PY -m cafa5ctrl.arch train --variant "$v" --device "$DEVICE" --seeds "$SEEDS" --threads "$THREADS" ;;
  cafa5ctrl_nbr_smoke)
    for v in gnn_1hop gnn_e34 gnn_rerank gnn_rerank_blind gnn_rerank_shuffle; do
      echo "== smoke: $v"; $PY -m cafa5ctrl.neighbours train --variant "$v" --smoke --device "$DEVICE"
    done ;;
  cafa5ctrl_nbr_report) $PY -m cafa5ctrl.neighbours report ${NBR_REPORT_ARGS:-} ;;
  cafa5ctrl_nbr_*)
    v=${stage#cafa5ctrl_nbr_}
    # shellcheck disable=SC2086
    $PY -m cafa5ctrl.neighbours train --variant "$v" --device "$DEVICE" --seeds "$SEEDS" --threads "$THREADS" ${NBR_TRAIN_ARGS:-} ;;
  cafa5ctrl_het_orthologs) $PY -m cafa5ctrl.orthologs --threads "$THREADS" ;;
  cafa5ctrl_het_smoke)
    for v in h_none h_all; do  # h_all runs every node and edge type; h_none the head alone
      echo "== smoke: $v"; $PY -m cafa5ctrl.hetero train --variant "$v" --smoke --device "$DEVICE"
    done ;;
  cafa5ctrl_het_fuse) $PY -m cafa5ctrl.hetero fuse --threads "$THREADS" ;;
  cafa5ctrl_het_report) $PY -m cafa5ctrl.hetero report ${HET_REPORT_ARGS:-} ;;
  cafa5ctrl_het_h_*)
    v=${stage#cafa5ctrl_het_}; keep=()
    case "$v" in h_none|h_all) keep=(--keep-seeds) ;; esac   # per-seed files for the seed spread of the two ends
    $PY -m cafa5ctrl.hetero train --variant "$v" ${keep[@]+"${keep[@]}"} --device "$DEVICE" --seeds "$SEEDS" --threads "$THREADS" ;;
  *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
