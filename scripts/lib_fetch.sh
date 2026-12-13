#!/usr/bin/env bash
# Shared download helper (source it): wget with a visible progress bar, the file name and the current try.
#   fetch <url> <out> [resume] [auth-header]    -> 0 when the file is there, 1 when all TRIES failed, 2 when the server says 404/403/410
#                                                  (the file does not exist there: not retried)
# Env: TRIES (default 5), TRY_WAIT_S (default 20), FETCH_LABEL (shown instead of the file name).
# Each try prints  ▶ <file>  try k/N  and wget's own bar (a line of dots per 64 MB when the output is a log, not a terminal).
# curl does not work on the server, so wget only.
fetch() {
  local url=$1 out=$2 resume=${3:-} header=${4:-}
  local name=${FETCH_LABEL:-$(basename "$out")} tries=${TRIES:-5} k prog=(--progress=dot:giga) auth=()
  [ -t 2 ] && prog=(--progress=bar:force:noscroll)
  [ -n "$header" ] && auth=(--header="$header")
  command -v wget >/dev/null || { echo "wget not found" >&2; return 1; }
  for k in $(seq 1 "$tries"); do
    echo "▶ $name  try $k/$tries" >&2
    echo "  url: $url" >&2
    if wget -q --show-progress "${prog[@]}" --tries=1 --timeout=60 ${resume:+-c} "${auth[@]}" -O "$out" "$url"; then return 0; fi
    echo "✗ $name  try $k/$tries failed" >&2
    code=$(wget --spider -S -q --timeout=30 --tries=1 "${auth[@]}" "$url" 2>&1 | awk '/HTTP\//{c=$2} END{print c}')
    case "$code" in 404 | 403 | 410) echo "  server answers HTTP $code: $url does not exist (not retrying)" >&2; rm -f "$out"; return 2 ;; esac
    [ "$k" -lt "$tries" ] && sleep "${TRY_WAIT_S:-20}"
  done
  return 1
}
