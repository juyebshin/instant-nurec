#!/bin/bash
# DDAD train+val (DDAD.tar, 275.3 GB, md5 c0da97967f76da80f86d6f97d0d98904 per github.com/TRI-ML/DDAD), laid out the
# way tools/data_process/dataloaders/ddad_loader.py reads it (data_root=public_datasets/ddad/ddad_train_val/ddad.json):
#
#   $DATA_ROOT/ddad/ddad_train_val/ddad.json
#   $DATA_ROOT/ddad/ddad_train_val/000000/{rgb,point_cloud,calibration,...}
#
# Default: resumable download, md5 check, extract, delete the tar (needs ~550 GB free while extracting).
# STREAM=1: download straight into tar (needs ~275 GB, md5 checked on the fly, but cannot resume: an
#           interruption restarts from zero).
# VERIFY=0: skip the md5 check of the downloaded tar (it reads 275 GB, ~10-20 min).
#   usage: DATA_ROOT=~/data bash download_ddad.sh
source "$(dirname "$(readlink -f "$0")")/_lib.sh"

URL=https://tri-ml-public.s3.amazonaws.com/github/DDAD/datasets/DDAD.tar
MD5=c0da97967f76da80f86d6f97d0d98904
OUT="$DATA_ROOT/ddad"
TAR="$OUT/_archives/DDAD.tar"

if is_done ddad/extract; then
    log "ddad: already done ($OUT/ddad_train_val)"
elif [[ "${STREAM:-0}" == 1 ]]; then
    check_space $((280 * 1000000000)) "$OUT"
    log "ddad: streaming $URL into $OUT"
    fifo=$(mktemp -u)
    mkfifo "$fifo"
    tar -x -C "$OUT" < "$fifo" &
    tar_pid=$!
    sum=$(curl -L -sS --retry 10 --connect-timeout 60 "$URL" | tee "$fifo" | md5sum | cut -d' ' -f1)
    wait "$tar_pid" || { log "ERROR: tar failed"; exit 1; }
    rm -f "$fifo"
    [[ "$sum" == "$MD5" ]] || { log "ERROR: md5 $sum != $MD5, delete $OUT/ddad_train_val and rerun"; exit 1; }
    mark_done ddad/extract
else
    check_space $((555 * 1000000000)) "$OUT"
    if ! is_done ddad/download; then
        log "ddad: downloading $URL (275.3 GB)"
        fetch "$URL" "$TAR"
        if [[ "${VERIFY:-1}" == 1 ]]; then
            log "ddad: checking md5"
            echo "$MD5  $TAR" | md5sum -c - || { log "ERROR: md5 mismatch, delete $TAR and rerun"; exit 1; }
        fi
        mark_done ddad/download
    fi
    log "ddad: extracting"
    tar -xf "$TAR" -C "$OUT"
    [[ "$KEEP_ARCHIVES" == 1 ]] || rm -f "$TAR"
    mark_done ddad/extract
fi

n_scenes=$(find "$OUT/ddad_train_val" -mindepth 1 -maxdepth 1 -type d | wc -l)
log "ddad done: $n_scenes scene dirs (expect 200), ddad.json: $(ls "$OUT/ddad_train_val/ddad.json" 2>/dev/null || echo MISSING)"
