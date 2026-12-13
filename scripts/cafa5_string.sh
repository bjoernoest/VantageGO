#!/usr/bin/env bash
# CAFA5 K3 data: STRING v11.5 (2021, before the 2023-08-21 deadline) for the species of the CAFA5 proteins. Needs internet:
# run on the login node after scripts/cafa5_prep.sh (needs data_cafa5/processed/proteins.parquet). Resumable, idempotent.
#   bash scripts/cafa5_string.sh                    # taxa with >= 200 proteins (prints how many proteins that covers)
#   MIN_PROTEINS=500 bash scripts/cafa5_string.sh   # fewer species, smaller download
#   DRY=1 bash scripts/cafa5_string.sh              # only list what would be fetched
set -uo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$ROOT"
if [ -f scripts/slurm/env.sh ]; then set +u; . scripts/slurm/env.sh; set -u; fi
PY=${GOBP_PY:-python}
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
MIN_PROTEINS=${MIN_PROTEINS:-200} DRY=${DRY:-0}
D=data_cafa5/raw/string/v11.5
mkdir -p "$D"
. "$ROOT/scripts/lib_fetch.sh"   # fetch <url> <out> [resume]: wget, shows the file, the url and the try
# the taxon mapping (cafa5.string_species) needs STRING's list of genomes and NCBI's taxonomy (nodes.dmp): taxa the proteins carry
# (S288C 559292, E. coli K-12 83333) are filed by STRING under other ids (4932, 511145)
SPECIES="$D/species.v11.5.txt"; NODES="$(dirname "$D")/nodes.dmp"
if [ "$DRY" != 1 ]; then
  [ -s "$SPECIES" ] || fetch "https://stringdb-static.org/download/species.v11.5.txt" "$SPECIES" || { echo "cannot fetch the STRING species list" >&2; rm -f "$SPECIES"; exit 1; }
  if [ ! -s "$NODES" ]; then
    tgz="$(dirname "$D")/taxdump.tar.gz"
    FETCH_LABEL="taxdump.tar.gz (NCBI taxonomy)" fetch "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz" "$tgz" resume || { echo "cannot fetch the NCBI taxonomy" >&2; exit 1; }
    tar -xzf "$tgz" -C "$(dirname "$D")" nodes.dmp && rm -f "$tgz" || { echo "taxdump.tar.gz is damaged: removed, rerun" >&2; rm -f "$tgz"; exit 1; }
  fi
fi
"$PY" -m cafa5.string_net --list --min-proteins "$MIN_PROTEINS"
list=$("$PY" -m cafa5.string_net --urls --min-proteins "$MIN_PROTEINS")
echo "$(echo "$list" | wc -l) files"
[ "$DRY" = 1 ] && { echo "$list" | head -6; echo "[dry] nothing downloaded"; exit 0; }
fail=0 skipped=0
while IFS=$'\t' read -r name url; do
  [ -s "$D/$name" ] && gzip -t "$D/$name" 2>/dev/null && continue   # already here and intact
  echo "fetch $name"
  fetch "$url" "$D/$name" resume; rc=$?
  if [ $rc = 2 ]; then echo "skipped: $name (not on STRING)"; skipped=$((skipped+1))
  elif [ $rc != 0 ]; then echo "FAILED: $name ($url)"; fail=$((fail+1)); rm -f "$D/$name"; fi
done <<<"$list"
echo "done: $skipped not on STRING (skipped), $fail failed (a taxon STRING does not have fails here and is skipped by cafa5.net); size: $(du -sh "$D" | cut -f1)"
