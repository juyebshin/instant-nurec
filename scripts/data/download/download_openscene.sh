#!/bin/bash
# OpenScene v1.1 (nuPlan at 2 Hz, 8 cameras + merged LiDAR) from huggingface.co/datasets/OpenDriveLab/OpenScene,
# laid out for tools/data_process/dataloaders/open_scene_loader.py (data_root=public_datasets/openscene) and NavSim:
#
#   $DATA_ROOT/openscene/meta_datas/<split>/<log>.pkl                  all metadata of the split
#   $DATA_ROOT/openscene/sensor_blobs/<split>/<log>/{CAM_*,MergedPointCloud}/...
#   $DATA_ROOT/openscene/navsim_logs/<split>/<log>.pkl               -> meta_datas; only logs whose camera AND LiDAR
#                                                                      shards finished, so a partial download is usable
#   $DATA_ROOT/openscene/sensor_blobs/all_sensor_blobs/<log>        -> ../<split>/<log>  (the path DVGT reads)
#
# Sensor data is sharded; camera shard i and LiDAR shard i hold the same logs (index: _index/*.json).
#   trainval: 200 shards, 1.24 TB camera + 0.88 TB LiDAR (~10.6 GB per shard pair), metadata 7.05 GB
#   test:      32 shards, 128 GB camera + 93 GB LiDAR (~6.9 GB per shard pair),    metadata 0.48 GB
# SHARDS=a-b downloads a subset (e.g. SHARDS=0-49 is a quarter of trainval). Idempotent: rerun to resume or extend.
#   usage: DATA_ROOT=~/data JOBS=6 bash download_openscene.sh trainval
#          DATA_ROOT=~/data JOBS=6 bash download_openscene.sh test
source "$(dirname "$(readlink -f "$0")")/_lib.sh"

SPLIT=${1:-}
case "$SPLIT" in
    trainval) N=200; PER_SHARD=10700000000 ;;
    test)     N=32;  PER_SHARD=7000000000 ;;
    *) echo "usage: [SHARDS=a-b] bash download_openscene.sh trainval|test"; exit 1 ;;
esac
SHARDS=${SHARDS:-0-$((N - 1))}
FIRST=${SHARDS%-*}
LAST=${SHARDS#*-}
(( 0 <= FIRST && FIRST <= LAST && LAST < N )) || { echo "SHARDS must be within 0-$((N - 1))"; exit 1; }
HF=https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1
OUT="$DATA_ROOT/openscene"
ARC="$OUT/_archives"
INDEX="$OUT/_index/openscene_sensor_${SPLIT}_0-$((N - 1)).json"

get_tgz() {  # name url: every archive starts with openscene-v1.1/, which is stripped
    local name=$1 url=$2 tgz="$ARC/${2##*/}"
    is_done "openscene/$name" && return 0
    fetch "$url" "$tgz" || return 1
    tar -xzf "$tgz" --strip-components=1 -C "$OUT" || { log "ERROR: extract $tgz"; return 1; }
    [[ "$KEEP_ARCHIVES" == 1 ]] || rm -f "$tgz"
    mark_done "openscene/$name"
    log "openscene: $name"
}

check_space $(((LAST - FIRST + 1) * PER_SHARD + 8000000000 + JOBS * 20000000000)) "$OUT"
fetch "$HF/${INDEX##*/}" "$INDEX"
list=$(mktemp)
echo "meta_$SPLIT $HF/openscene_metadata_$SPLIT.tgz" > "$list"
for i in $(seq "$FIRST" "$LAST"); do
    for kind in camera lidar; do
        echo "${SPLIT}_${kind}_$i $HF/openscene_sensor_${SPLIT}_${kind}/openscene_sensor_${SPLIT}_${kind}_$i.tgz" >> "$list"
    done
done
log "openscene $SPLIT: metadata + shards $FIRST-$LAST ($(($(wc -l < "$list") - 1)) sensor archives) into $OUT"
status=0
run_parallel get_tgz "$list" || status=1
rm -f "$list"

log "openscene $SPLIT: linking logs whose camera and LiDAR shards are complete"
python3 - "$OUT" "$SPLIT" "$MARKERS/openscene" "$INDEX" <<'EOF'
import json, os, sys
out, split, markers, index = sys.argv[1:]
meta_dir = os.path.join(out, 'meta_datas', split)
logs_dir = os.path.join(out, 'navsim_logs', split)
all_dir = os.path.join(out, 'sensor_blobs', 'all_sensor_blobs')
os.makedirs(logs_dir, exist_ok=True)
os.makedirs(all_dir, exist_ok=True)
linked = no_meta = 0
for key, logs in json.load(open(index)).items():
    i = key.rsplit('_', 1)[1]
    if not all(os.path.exists(os.path.join(markers, f'{split}_{kind}_{i}.done')) for kind in ('camera', 'lidar')):
        continue
    for log in logs:
        if not os.path.exists(os.path.join(meta_dir, log + '.pkl')):
            no_meta += 1
            continue
        for link, target in ((os.path.join(logs_dir, log + '.pkl'), os.path.join('..', '..', 'meta_datas', split, log + '.pkl')),
                             (os.path.join(all_dir, log), os.path.join('..', split, log))):
            if not os.path.lexists(link):
                os.symlink(target, link)
        linked += 1
print(f'{linked} logs usable in navsim_logs/{split} (of {len(os.listdir(meta_dir))} in the metadata); '
      f'{no_meta} downloaded logs have no metadata')
EOF
if (( status != 0 )); then log "some archives failed (listed above); rerun the same command"; exit 1; fi
log "openscene $SPLIT done: $(du -sh --apparent-size "$OUT/sensor_blobs/$SPLIT" | cut -f1) of sensor data"
