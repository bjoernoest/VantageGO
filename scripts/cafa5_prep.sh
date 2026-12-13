#!/usr/bin/env bash
# CAFA5 track, data pull (cafa5_plan.md K0 / K1.1) for the cluster. Idempotent: finished files are skipped, partial
# downloads continue, every file is checked against its size / checksum and registered in data_cafa5/raw/MANIFEST.tsv.
#
#   bash scripts/cafa5_prep.sh                 # login node (internet), best inside tmux / screen
#   DRY=1 bash scripts/cafa5_prep.sh           # print what would be fetched, download nothing
#   sbatch scripts/cafa5_prep.sh               # only if compute nodes reach zenodo.org and kaggle.com
#
# Before the first run, once:
#   1. Accept the rules on https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/rules (your account).
#   2. Put your Kaggle API token in ~/.kaggle/kaggle.json (chmod 600) or export KAGGLE_USERNAME / KAGGLE_KEY.
#   3. pip install kaggle   (in the gobp environment)
# Steps (SKIP="zenodo kaggle evaluator data" to leave some out):
#   zenodo     full_evaluation, other_evaluations, baselines.tar.gz (about 3 GB) of record 22381862, md5-checked, unpacked
#   evaluator  CAFA-evaluator-PK at the pinned commit in its own venv data_cafa5/venv_pk (never the gobp environment)
#   kaggle     the competition files (training sequences / labels / taxonomy, target superset)
#   data       python -m cafa5.data: proteins.parquet and the propagated label matrices (needs the three steps above)
# Not included: ProtT5 embeddings of the ~280k proteins (a GPU job, asked for separately).
#SBATCH --job-name=cafa5-prep
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/cafa5_prep_%j.out
set -uo pipefail
ROOT=${ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}
cd "$ROOT"
if [ -f scripts/slurm/env.sh ]; then set +u; . scripts/slurm/env.sh; set -u; fi
PY=${GOBP_PY:-python}
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
DRY=${DRY:-0} SKIP=${SKIP:-} MAX_ROUNDS=${MAX_ROUNDS:-50} WAIT_S=${WAIT_S:-30}
RECORD=${RECORD:-22381862}
EVAL_COMMIT=e386b085e204ccfbd75a4f52c1a8b25987d8b465
COMP=cafa-5-protein-function-prediction
D=data_cafa5 RAW=data_cafa5/raw
MANIFEST=$RAW/MANIFEST.tsv
mkdir -p "$RAW" "$D/vendor" logs

skip() { [[ " $SKIP " == *" $1 "* ]]; }
run() { if [ "$DRY" = 1 ]; then echo "[dry] $*"; else "$@"; fi; }
size_of() { stat -c %s "$1" 2>/dev/null || echo 0; }
. "$ROOT/scripts/lib_fetch.sh"   # fetch <url> <out> [resume]: wget, shows the file and the try
register() {  # name url record version sha256 bytes
  [ -f "$MANIFEST" ] || printf 'name\turl\trecord\tversion_date\tsha256\tbytes\tdownloaded_at\n' >"$MANIFEST"
  grep -q "^$1	" "$MANIFEST" && return 0
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" "$6" "$(date -u +%FT%T+00:00)" >>"$MANIFEST"
}

# --- Zenodo ------------------------------------------------------------------------------------------------------
fetch_zenodo() {
  local meta="$RAW/zenodo_$RECORD/record.json"
  mkdir -p "$RAW/zenodo_$RECORD"
  [ "$DRY" = 1 ] && { echo "[dry] curl https://zenodo.org/api/records/$RECORD -> $meta; then each file, resumable"; return 0; }
  if ! fetch "https://zenodo.org/api/records/$RECORD" "$meta"; then
    echo "ERROR: cannot read the Zenodo record https://zenodo.org/api/records/$RECORD (curl and wget both failed, messages above)."
    echo "  Check 'env | grep -i proxy', run on a node with internet, or fetch the files elsewhere and copy them to $RAW/zenodo_$RECORD/."
    return 1
  fi
  local version
  version=$($PY -c "import json;print(json.load(open('$meta'))['metadata']['publication_date'])")
  # one line per file: key<TAB>size<TAB>md5
  $PY - "$meta" <<'PYEOF' >"$RAW/zenodo_$RECORD/files.tsv"
import json, sys
for f in json.load(open(sys.argv[1]))["files"]:
    print(f["key"], f["size"], f["checksum"].split(":")[-1], sep="\t")
PYEOF
  while IFS=$'\t' read -r key size md5; do
    case "$key" in full_evaluation.tar.gz | other_evaluations.tar.gz | baselines.tar.gz | README.md) ;; *) continue ;; esac
    local out="$RAW/zenodo_$RECORD/$key" url="https://zenodo.org/api/records/$RECORD/files/$key/content"
    if [ "$(size_of "$out")" = "$size" ] && [ "$(md5sum "$out" | cut -d' ' -f1)" = "$md5" ]; then
      echo "ok (already here): $key"
    else
      local r
      for r in $(seq 1 "$MAX_ROUNDS"); do
        echo "fetch $key (round $r, $(size_of "$out") of $size bytes)"
        fetch "$url" "$out" resume || true
        [ "$(size_of "$out")" = "$size" ] && break
        sleep "$WAIT_S"
      done
      if [ "$(md5sum "$out" | cut -d' ' -f1)" != "$md5" ]; then echo "ERROR: $key is damaged (md5 differs); rerun"; return 1; fi
    fi
    register "zenodo_$RECORD/$key" "$url" "$RECORD" "$version" "$(sha256sum "$out" | cut -d' ' -f1)" "$size"
  done <"$RAW/zenodo_$RECORD/files.tsv"
  # unpack the evaluation archives next to each other (the code reads data_cafa5/raw/eval/full_evaluation)
  mkdir -p "$RAW/eval" "$RAW/baselines"
  [ -f "$RAW/eval/full_evaluation/IA_t0.tsv" ] || tar -xzf "$RAW/zenodo_$RECORD/full_evaluation.tar.gz" -C "$RAW/eval"
  [ -d "$RAW/eval/other_evaluations" ] || tar -xzf "$RAW/zenodo_$RECORD/other_evaluations.tar.gz" -C "$RAW/eval"
  if [ -f "$RAW/zenodo_$RECORD/baselines.tar.gz" ] && [ -z "$(ls -A "$RAW/baselines" 2>/dev/null)" ]; then
    tar -xzf "$RAW/zenodo_$RECORD/baselines.tar.gz" -C "$RAW/baselines"
  fi
  ls "$RAW/eval/full_evaluation" "$RAW/baselines" | head -40
}

# --- CAFA-evaluator-PK in its own venv ---------------------------------------------------------------------------
setup_evaluator() {
  local v="$D/vendor/CAFA-evaluator-PK"
  if [ ! -d "$v/.git" ]; then run git clone https://github.com/claradepaolis/CAFA-evaluator-PK "$v"; fi
  run git -C "$v" checkout "$EVAL_COMMIT"
  [ -x "$D/venv_pk/bin/cafaeval" ] || { run python3 -m venv "$D/venv_pk" && run "$D/venv_pk/bin/pip" install -q "$v"; }
  [ "$DRY" = 1 ] || "$D/venv_pk/bin/cafaeval" --help >/dev/null && echo "evaluator ready: $D/venv_pk/bin/cafaeval"
}

# --- Kaggle ------------------------------------------------------------------------------------------------------
link_kaggle_files() {  # the files can sit in sub-folders (Train/, Test (targets)/): link them next to each other
  # absolute targets: a link made from a relative path ("data_cafa5/raw/kaggle/Train/x") would dangle inside the folder
  local k=$1 f
  find "$k" -mindepth 2 -type f \( -name '*.fasta' -o -name '*.tsv' -o -name '*.txt' -o -name '*.obo' \) -print0 |
    while IFS= read -r -d '' f; do ln -sf "$(readlink -f "$f")" "$k/$(basename "$f")"; done
}

fetch_kaggle() {
  local k="$RAW/kaggle"
  mkdir -p "$k"
  find "$k" -maxdepth 1 -xtype l -delete 2>/dev/null || true   # links an earlier run left dangling
  link_kaggle_files "$k"
  if [ -f "$k/train_terms.tsv" ] && [ -f "$k/train_sequences.fasta" ] && [ -f "$k/testsuperset.fasta" ]; then echo "ok (already here): kaggle files"; return 0; fi
  if [ "$DRY" = 1 ]; then echo "[dry] kaggle competitions download -c $COMP -p $k; unzip"; return 0; fi
  if [ ! -f "$HOME/.kaggle/kaggle.json" ] && [ -z "${KAGGLE_KEY:-}" ]; then echo "ERROR: no Kaggle token (~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY; chmod 600 the file)"; return 1; fi
  # the `kaggle` command can be missing from PATH while the package imports (pip --user, another env's bin): call the package
  if command -v kaggle >/dev/null; then kg() { kaggle "$@"; }
  elif "$PY" -c "import kaggle.cli" >/dev/null 2>&1; then
    kg() { "$PY" -c "import sys; from kaggle.cli import main; sys.argv[0] = 'kaggle'; main()" "$@"; }
  else
    echo "ERROR: 'import kaggle.cli' fails with $PY ($("$PY" -c 'import sys; print(sys.executable)')). The reason:"
    "$PY" -c "import kaggle.cli" 2>&1 | tail -5
    echo "  (kaggle versions before 1.7 authenticate at import time: 'Could not find kaggle.json' means the token is missing or not chmod 600;"
    echo "   'No module named kaggle' means another python than the one that has it: set GOBP_PY=/path/to/the/right/python)"
    return 1
  fi
  kg competitions download -c "$COMP" -p "$k" || { echo "ERROR: download failed; have you accepted the competition rules on kaggle.com?"; return 1; }
  for z in "$k"/*.zip; do [ -f "$z" ] && unzip -n -q "$z" -d "$k"; done
  # the files can sit in sub-folders (Train/, Test/): bring them next to each other
  link_kaggle_files "$k"
  for f in train_terms.tsv train_taxonomy.tsv train_sequences.fasta testsuperset.fasta; do
    [ -e "$k/$f" ] || echo "WARNING: $f not found in $k; the file names differ from cafa5_plan.md, list the folder and adapt cafa5/data.py"
  done
  ls -la "$k" | head -30
  local f
  for f in "$k"/*.tsv "$k"/*.fasta "$k"/*.txt; do
    [ -f "$f" ] && [ ! -L "$f" ] && register "kaggle/$(basename "$f")" "kaggle:$COMP" "-" "-" "$(sha256sum "$f" | cut -d' ' -f1)" "$(size_of "$f")"
  done
}

# --- Build the label matrices ------------------------------------------------------------------------------------
build_data() {
  run "$PY" -m cafa5.data --kaggle "$RAW/kaggle" --obo "$RAW/eval/full_evaluation/go-basic.obo"
}

rc=0
skip zenodo || fetch_zenodo || rc=1
skip evaluator || setup_evaluator || rc=1
skip kaggle || fetch_kaggle || rc=1
if skip data; then :; elif [ "$rc" = 0 ]; then build_data || rc=1; else echo "data step skipped: an earlier step failed"; fi
echo "done (exit $rc). Next: check $RAW/MANIFEST.tsv and the counts printed by cafa5.data (paper: 142,246 train / 141,865 target proteins)."
exit $rc
