# shellcheck shell=bash
# Helpers shared by download_{kitti,ddad,openscene}.sh. Source it, do not run it.
#
# Environment knobs (all optional):
#   DATA_ROOT      where datasets go                       (default: ~/data)
#   JOBS           archives downloaded/extracted at once   (default: 4)
#   KEEP_ARCHIVES  1 = keep .zip/.tar/.tgz after extracting (default: 0, delete to save space)
#   HF_TOKEN       Hugging Face token, sent to huggingface.co only (avoids anonymous rate limits)
#   ARIA_CONN      connections per file when aria2c is installed (default: 8)
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-$HOME/data}"
JOBS="${JOBS:-4}"
KEEP_ARCHIVES="${KEEP_ARCHIVES:-0}"
MARKERS="$DATA_ROOT/.download_markers"

log() { echo "[$(date '+%F %T')] $*"; }

auth_args() {  # only for huggingface.co URLs
  if [[ -n "${HF_TOKEN:-}" && "$1" == https://huggingface.co/* ]]; then
    printf '%s\n' "-H" "Authorization: Bearer $HF_TOKEN"
  fi
}

remote_size() {  # url -> Content-Length of the final response (HF redirects to a CDN)
  local url=$1 args=()
  mapfile -t args < <(auth_args "$url")
  curl -sIL --retry 5 --max-time 120 "${args[@]}" "$url" \
    | awk 'tolower($1)=="content-length:"{n=$2} END{gsub("\r","",n); print n}'
}

fetch() {  # url dest: resumable download, then size-checked against the server
  local url=$1 dest=$2 want have try args=()
  want=$(remote_size "$url") || true
  if [[ -z "$want" ]]; then log "ERROR: cannot get size of $url"; return 1; fi
  mkdir -p "$(dirname "$dest")"
  for try in 1 2 3 4 5 6 7 8 9 10; do
    have=$(stat -c %s "$dest" 2>/dev/null || echo 0)
    [[ "$have" == "$want" ]] && return 0
    if (( have > want )); then rm -f "$dest"; fi
    mapfile -t args < <(auth_args "$url")
    if command -v aria2c > /dev/null; then
      local hdr=()
      [[ ${#args[@]} -eq 2 ]] && hdr=(--header="${args[1]}")
      aria2c -c -x "${ARIA_CONN:-8}" -s "${ARIA_CONN:-8}" --file-allocation=none --auto-file-renaming=false \
        --console-log-level=warn --summary-interval=0 --download-result=hide "${hdr[@]}" \
        -d "$(dirname "$dest")" -o "$(basename "$dest")" "$url" || true
    else
      curl -L -sS -C - --retry 10 --retry-delay 15 --connect-timeout 60 "${args[@]}" -o "$dest" "$url" || true
    fi
  done
  have=$(stat -c %s "$dest" 2>/dev/null || echo 0)
  if [[ "$have" != "$want" ]]; then log "ERROR: $dest is $have bytes, server says $want"; return 1; fi
}

is_done()   { [[ -f "$MARKERS/$1.done" ]]; }
mark_done() { mkdir -p "$(dirname "$MARKERS/$1")"; touch "$MARKERS/$1.done"; }

run_parallel() {  # fn list_file: calls `fn <words of line>` for each line, JOBS at a time; fails if any call failed
  local fn=$1 list=$2 failed line
  failed=$(mktemp)
  while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    # shellcheck disable=SC2086
    { $fn $line || echo "$line" >> "$failed"; } &
    while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n || true; done
  done < "$list"
  wait || true
  if [[ -s "$failed" ]]; then
    log "FAILED ($(wc -l < "$failed")) -- rerun the same command to retry:"; cat "$failed"; rm -f "$failed"; return 1
  fi
  rm -f "$failed"
}

check_space() {  # needed_bytes dir
  local need=$1 dir=$2 avail
  mkdir -p "$dir"
  avail=$(df -B1 --output=avail "$dir" | tail -1 | tr -d ' ')
  log "free space at $dir: $((avail / 1000000000)) GB, this download needs about $((need / 1000000000)) GB"
  if (( avail < need )); then
    log "WARNING: not enough free space. Ctrl-C now, or wait 15 s to continue anyway."
    sleep 15
  fi
}
