#!/usr/bin/env bash
# The work of each K8 stage (heterogeneous GNN on CAFA5, src/cafa5het, CAFA5HET_RUN.md); no other track is touched.
#   bash scripts/slurm/stages_cafa5het.sh <cafa5het_stats | cafa5het_smoke | cafa5het_homology | cafa5het_<variant> | cafa5het_<variant>__<ASPECT> |
#                                          cafa5het_merge__<variant> | cafa5het_report | cafa5het_graphlets>
# variant: a key of cafa5het.run.VARIANT_FLAGS (het_full het_noev het_noexp het_noipr het_base het_knn het_channels
# het_channels_clean het_channels_topk het_channels_att). Every variant stage
# reads the final ground truth once (the model and its two fusions) and appends to reports/cafa5het/final_runs.log.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
. "$ROOT/scripts/slurm/config.sh"
cd "$ROOT"
PY=${GOBP_PY:-python}
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
stage=${1:?stage name}; shift || true
case "$stage" in cafa5het_smoke|cafa5het_het_*)
  if [ "$DEVICE" = cuda ] && [ -e scripts/check_gpu.py ]; then
    $PY scripts/check_gpu.py --quick --min-mem-gb "${GPU_MEM_GB:-0}" || { echo "stage $stage needs a usable GPU" >&2; exit 4; }
  fi ;;
esac
THREADS=${SLURM_CPUS_PER_TASK:-16}
case "$stage" in
  cafa5het_stats) $PY -m cafa5het.run --stats-only --name stats ;;
  cafa5het_homology) $PY -m cafa5het.homology search --threads "$THREADS" ;;  # all-against-all MMseqs2 (needs mmseqs)
  cafa5het_smoke) $PY -m cafa5het.run --smoke --device "$DEVICE" ${HET_ARGS:-} ;;
  cafa5het_report) $PY -m cafa5het.run --report ;;
  # graphlet orbits of the STRING graph (C counter, compiled here) and their association with BP term groups (CPU)
  cafa5het_graphlets) $PY -m cafa5het.graphlets all --min-score "${GRAPHLET_SCORE:-700}" --depth "${GRAPHLET_DEPTH:-4}" ;;
  cafa5het_merge__*)  # the three per-aspect runs of a variant -> <variant>_split, scored once and fused
    v=${stage#cafa5het_merge__}
    $PY -m cafa5het.run --merge "${v}_BPO,${v}_MFO,${v}_CCO" --name "${v}_split" --threads "$THREADS" ;;
  cafa5het_het_*__BPO|cafa5het_het_*__MFO|cafa5het_het_*__CCO)  # one aspect of a variant (own message passing and channel weights)
    rest=${stage#cafa5het_}; v=${rest%__*}; asp=${rest##*__}
    flags=$($PY -c "import sys; from cafa5het.run import VARIANT_FLAGS as V; sys.exit(f'unknown variant {sys.argv[1]}') if sys.argv[1] not in V else print(V[sys.argv[1]])" "$v")
    # shellcheck disable=SC2086  # the flags are words
    $PY -m cafa5het.run --name "${v}_${asp}" $flags --aspect "$asp" --device "$DEVICE" --seeds "${HET_SEEDS:-3}" --threads "$THREADS" ${HET_ARGS:-} ;;
  cafa5het_het_*)
    v=${stage#cafa5het_}
    flags=$($PY -c "import sys; from cafa5het.run import VARIANT_FLAGS as V; sys.exit(f'unknown variant {sys.argv[1]}') if sys.argv[1] not in V else print(V[sys.argv[1]])" "$v")
    # shellcheck disable=SC2086  # the flags are words
    $PY -m cafa5het.run --name "$v" $flags --device "$DEVICE" --seeds "${HET_SEEDS:-3}" --threads "$THREADS" ${HET_ARGS:-} ;;
  *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
