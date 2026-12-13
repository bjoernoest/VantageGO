#!/usr/bin/env bash
# CAFA5 K5 data pull (cafa5_plan.md K5), login node (internet). Idempotent: finished files are skipped, partial downloads
# continue, every download is verified and every step is followed by its check (python -m cafa5ext.checks), so a bad file
# stops the pipeline here and not three days into a GPU job.
#
#   bash scripts/cafa5ext_prep.sh                  # all steps
#   SKIP="build" bash scripts/cafa5ext_prep.sh     # downloads only (submit_cafa5ext.sh builds on a compute node)
#   DRY=1 bash scripts/cafa5ext_prep.sh            # print what would be done
# Steps (SKIP="vendor interpro string build" leaves some out):
#   inputs    check that the frozen CAFA5 track's data exists (scripts/cafa5_prep.sh must have run: labels, proteins)
#   vendor    DeepGraphGO and DeepGOZero cloned at the pinned commits into data_cafa5ext/vendor (reference only)
#   interpro  protein2ipr.dat.gz of InterPro 94.0 (2023-05-09, 18.8 GB), checked with gzip -t (no md5)
#   string    STRING v11.5 files for the species of the CAFA5 proteins (scripts/cafa5_string.sh, resumable)
#   build     python -m cafa5ext.interpro build -> processed/interpro.npz (streams the 18.8 GB; about an hour)
set -uo pipefail
ROOT=${ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}
cd "$ROOT"
if [ -f scripts/slurm/env.sh ]; then set +u; . scripts/slurm/env.sh; set -u; fi
PY=${GOBP_PY:-python}
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
DRY=${DRY:-0} SKIP=${SKIP:-}
V=data_cafa5ext/vendor
mkdir -p "$V" logs
skip() { [[ " $SKIP " == *" $1 "* ]]; }
run() { if [ "$DRY" = 1 ]; then echo "[dry] $*"; else "$@"; fi; }
fail() { echo "cafa5ext_prep: $*" >&2; exit 1; }

skip inputs || { run "$PY" -m cafa5ext.checks inputs || fail "the CAFA5 inputs are missing: run scripts/cafa5_prep.sh first"; }

pin() {  # pin <name> <url> <commit>
  [ -d "$V/$1/.git" ] || run git clone -q "$2" "$V/$1" || fail "git clone $2 failed"
  [ "$DRY" = 1 ] || { git -C "$V/$1" fetch -q --depth 1 origin "$3" 2>/dev/null; git -C "$V/$1" checkout -q "$3" || fail "$1: commit $3 not found"; }
  echo "vendor $1 at $3"
}
skip vendor || {
  pin DeepGraphGO https://github.com/yourh/DeepGraphGO.git efdb1cb9425f4f48e4613c0a89e603f5542bcb19
  pin deepgozero https://github.com/bio-ontology-research-group/deepgozero.git 4507529ebb182749bdcc1bbfc2677d2357912af8
}

skip interpro || {
  run "$PY" -m cafa5ext.interpro download || fail "the InterPro download did not verify"
  run "$PY" -m cafa5ext.checks download || fail "the InterPro file failed its check"
}

skip string || {
  # always run the STRING script: it skips every file that is already complete and fetches only the missing ones
  run bash scripts/cafa5_string.sh || fail "the STRING download failed"
  run "$PY" -m cafa5ext.checks graph || fail "no usable STRING files"
}

skip build || {
  run "$PY" -m cafa5ext.interpro build || fail "building the InterPro matrix failed"
  run "$PY" -m cafa5ext.checks interpro || fail "the InterPro matrix failed its check"
}
echo "cafa5ext_prep done"
