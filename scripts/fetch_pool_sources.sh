#!/usr/bin/env bash
# Fetch the merged-pool sources (plan_next.md part B) outside the pipeline: the all-species GOA GAF of both split
# starts (goa_uniprot_all.gaf.211 / .221, 15 + 17 GB) and the Swiss-Prot FASTA. The `merged` stage never downloads
# them; it only checks that they are here and intact.
#
#   bash scripts/fetch_pool_sources.sh              # on a node with internet (login node), best inside tmux / screen
#   sbatch scripts/fetch_pool_sources.sh            # only if compute nodes can reach ftp.ebi.ac.uk
#
# Files already here are never downloaded again: a file verified before - registered in raw/MANIFEST.tsv (same URL,
# same size; rows are written only for intact files) or marked by an earlier run of this script (<file>.ok holding
# its size) - is skipped without any network access or test; any other file that is present is tested with `gzip -t` first and
# kept if intact, whatever size the server or a proxy reports. Only a missing or damaged file is fetched: every
# round continues the partial file (wget -c / curl -C -) until it has the server's full size and `gzip -t` passes.
# A scanning proxy that holds the first bytes back is fine (long read timeout). A damaged file that is complete or
# larger than the server's is moved to *.corrupt (never deleted) and fetched again from the start. At the end the
# files are registered (python -m gobp.download --check-only).
# Settings: MAX_ROUNDS (default 100), WAIT_S between rounds (default 30), READ_TIMEOUT_S (default 900),
# FORCE=1 (fetch again even when a file is present).
# Testing: POOL_ITEMS=<file of url<TAB>path lines> replaces the list from data.yaml, SKIP_REGISTER=1 skips the end.
#SBATCH --job-name=gobp-fetch-pool
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=48:00:00
#SBATCH --output=logs/fetch_pool_%j.out
set -uo pipefail
ROOT=${ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}
export ROOT
cd "$ROOT"
. scripts/slurm/env.sh
PY=${GOBP_PY:-python}
MAX_ROUNDS=${MAX_ROUNDS:-100} WAIT_S=${WAIT_S:-30} READ_TIMEOUT_S=${READ_TIMEOUT_S:-900}

remote_size() {  # Content-Length of the final response, empty if the server / proxy does not say
  curl -sIL --max-time 600 "$1" 2>/dev/null | tr -d '\r' | awk 'tolower($1) == "content-length:" {s = $2} END {print s}'
}
size_of() { stat -c %s "$1" 2>/dev/null || echo 0; }
resume() {  # one resumable transfer attempt into $2
  if command -v wget >/dev/null; then
    wget -c --tries=1 --timeout="$READ_TIMEOUT_S" --read-timeout="$READ_TIMEOUT_S" -O "$2" "$1"
  else
    curl -fL -C - --retry 0 --speed-time "$READ_TIMEOUT_S" --speed-limit 1 -o "$2" "$1"
  fi
}

verified() {  # verified() <path> [registered size]: registered intact in the manifest, or passed gzip -t in an earlier run,
  # and not changed in size since
  local size; size=$(size_of "$1")
  { [ -n "${2:-}" ] && [ "$2" = "$size" ]; } || { [ -f "$1.ok" ] && [ "$(cat "$1.ok" 2>/dev/null)" = "$size" ]; }
}
mark_ok() { size_of "$1" > "$1.ok"; }
aside() {  # move a damaged file to <file>.corrupt[.n] (never overwriting an earlier one); prints the new name
  local dst="$1.corrupt" i=1
  while [ -e "$dst" ]; do dst="$1.corrupt.$i"; i=$((i + 1)); done
  mv -f "$1" "$dst" && echo "$dst"
}

fetch_one() {  # fetch_one <url> <path> [size registered in the manifest]
  local url=$1 path=$2 reg=${3:-} want have round stalled=0 last=-1 bad=-1
  mkdir -p "$(dirname "$path")"
  echo "== $path"
  have=$(size_of "$path")
  if [ -z "${FORCE:-}" ] && [ "$have" -gt 0 ]; then  # the local file first: no network for a file that is intact
    if verified "$path" "$reg"; then echo "   verified earlier ($have bytes): skipped"; return 0; fi
    echo "   present ($have bytes): testing the gzip stream before downloading anything (takes a few minutes)"
    if gzip -t "$path" 2>/dev/null; then mark_ok "$path"; echo "   intact: kept, nothing downloaded"; return 0; fi
    echo "   incomplete or damaged: continuing the download"
  fi
  rm -f "$path.ok"
  want=$(remote_size "$url")
  echo "   from $url (server size: ${want:-unknown})"
  for ((round = 1; round <= MAX_ROUNDS; round++)); do
    have=$(size_of "$path")
    if [ -n "$want" ] && [ "$have" -gt "$want" ]; then  # damaged (it failed gzip -t above): keep it, start over
      echo "   larger than the server's file and not intact: moved to $(aside "$path"), starting over"
      have=0
    fi
    if [ -z "$want" ] || [ "$have" -lt "$want" ]; then
      echo "   round $round: have $have bytes, resuming"
      resume "$url" "$path" || echo "   transfer interrupted (exit $?)"
      have=$(size_of "$path")
    fi
    if [ -n "$want" ] && [ "$have" -lt "$want" ]; then
      if [ "$have" = "$last" ]; then stalled=$((stalled + 1)); else stalled=0; fi
      last=$have
      if [ "$stalled" -ge 5 ]; then echo "   no progress in 5 rounds: does the proxy allow resuming (HTTP Range)?"; fi
      sleep "$WAIT_S"; continue
    fi
    echo "   complete ($have bytes): testing the gzip stream (takes a few minutes)"
    if gzip -t "$path" 2>/dev/null; then mark_ok "$path"; echo "   ok"; return 0; fi
    if [ -z "$want" ] && [ "$have" != "$last" ]; then  # size unknown: maybe just truncated, try to continue
      last=$have; echo "   gzip test failed and the server size is unknown: trying to continue"; sleep "$WAIT_S"; continue
    fi
    if [ "$have" = "$bad" ]; then  # the same damaged answer twice: an error or proxy page, not a transfer problem
      echo "   the server sent the same damaged $have bytes twice (a proxy or error page?): giving up, see $(aside "$path")" >&2
      return 1
    fi
    bad=$have
    echo "   complete but corrupt: moved to $(aside "$path"), fetching again from the start"
    last=-1; stalled=0
  done
  echo "   gave up after $MAX_ROUNDS rounds: rerun the script to continue" >&2
  return 1
}

# url<TAB>path<TAB>registered size of every item of the `merged` download group (configs/data.yaml; the size is
# that of the manifest row with the same URL, empty if there is none)
if [ -n "${POOL_ITEMS:-}" ]; then mapfile -t ITEMS < "$POOL_ITEMS"; else
mapfile -t ITEMS < <("$PY" - <<'PYEOF'
from gobp.download import dest_path, load_downloads, read_manifest

manifest = read_manifest()
for i in load_downloads():
    if i["group"] == "merged":
        row = manifest.get(i["name"])
        size = row["bytes"] if row and row.get("url") == i["url"] else ""
        print(f"{i['url']}\t{dest_path(i)}\t{size}")
PYEOF
)
fi
[ "${#ITEMS[@]}" -gt 0 ] || { echo "could not read the download list (is the gobp environment active?)" >&2; exit 2; }
failed=0
for line in "${ITEMS[@]}"; do
  IFS=$'\t' read -r url path reg <<< "$line"
  fetch_one "$url" "$path" "${reg:-}" || failed=1
done
if [ -z "${SKIP_REGISTER:-}" ]; then
  echo; echo "== registering the files (python -m gobp.download --only merged --check-only)"
  "$PY" -m gobp.download --only merged --check-only || failed=1
fi
if [ "$failed" = 0 ]; then
  echo "all pool sources are in place: submit with WITH_POOL=1 scripts/slurm/submit_pipeline.sh --from merged ..."
else
  echo "some files are not complete yet: rerun bash scripts/fetch_pool_sources.sh" >&2
fi
exit "$failed"
