#!/bin/bash
# KITTI raw (synced + rectified: 156 drives + 5 calibration zips, 196.6 GB) and the official depth annotations
# (data_depth_annotated.zip, 14.2 GB), laid out the way tools/data_process/dataloaders/kitti_loader.py reads it:
#
#   $DATA_ROOT/kitti/2011_09_26/calib_{cam_to_cam,imu_to_velo,velo_to_cam}.txt
#   $DATA_ROOT/kitti/2011_09_26/2011_09_26_drive_0001_sync/{image_02,image_03,velodyne_points,oxts}/...
#   $DATA_ROOT/kitti/official_depth_annotation/{train,val}/<drive>_sync/proj_depth/groundtruth/image_0{2,3}/*.png
#
# Drive list = the raw_data_downloader script that docs/data_preparation.md points to (all raw drives).
# Idempotent: rerun the same command to resume after an interruption.
#   usage: DATA_ROOT=~/data JOBS=4 bash download_kitti.sh
source "$(dirname "$(readlink -f "$0")")/_lib.sh"

OUT="$DATA_ROOT/kitti"
ARC="$OUT/_archives"
RAW=https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data
declare -A DRIVES=(
    [2011_09_26]="0001 0002 0005 0009 0011 0013 0014 0015 0017 0018 0019 0020 0022 0023 0027 0028 0029 0032 0035 0036
      0039 0046 0048 0051 0052 0056 0057 0059 0060 0061 0064 0070 0079 0084 0086 0087 0091 0093 0095 0096 0101 0104
      0106 0113 0117 0119"
    [2011_09_28]="0001 0002 0016 0021 0034 0035 0037 0038 0039 0043 0045 0047 0053 0054 0057 0065 0066 0068 0070 0071
      0075 0077 0078 0080 0082 0086 0087 0089 0090 0094 0095 0096 0098 0100 0102 0103 0104 0106 0108 0110 0113 0117
      0119 0121 0122 0125 0126 0128 0132 0134 0135 0136 0138 0141 0143 0145 0146 0149 0153 0154 0155 0156 0160 0161
      0162 0165 0166 0167 0168 0171 0174 0177 0179 0183 0184 0185 0186 0187 0191 0192 0195 0198 0199 0201 0204 0205
      0208 0209 0214 0216 0220 0222 0225"
    [2011_09_29]="0004 0026 0071 0108"
    [2011_09_30]="0016 0018 0020 0027 0028 0033 0034 0072"
    [2011_10_03]="0027 0034 0042 0047 0058"
)

get_zip() {  # name url target_dir
    local name=$1 url=$2 target=$3 zip="$ARC/${2##*/}"
    is_done "kitti/$name" && return 0
    fetch "$url" "$zip" || return 1
    unzip -q -o "$zip" -d "$target" || { log "ERROR: unzip $zip"; return 1; }
    [[ "$KEEP_ARCHIVES" == 1 ]] || rm -f "$zip"
    mark_done "kitti/$name"
    log "kitti: $name"
}

check_space $((215 * 1000000000 + JOBS * 22 * 1000000000)) "$OUT"
list=$(mktemp)
for date in "${!DRIVES[@]}"; do
    echo "${date}_calib $RAW/${date}_calib.zip $OUT" >> "$list"
    for n in ${DRIVES[$date]}; do
        d="${date}_drive_${n}"
        echo "$d $RAW/$d/${d}_sync.zip $OUT" >> "$list"
    done
done
echo "data_depth_annotated https://s3.eu-central-1.amazonaws.com/avg-kitti/data_depth_annotated.zip $OUT/official_depth_annotation" >> "$list"
log "kitti: $(wc -l < "$list") archives into $OUT"
run_parallel get_zip "$list"
rm -f "$list"

# sanity: every drive has both cameras, and the depth annotation split is there
n_drives=$(find "$OUT" -mindepth 2 -maxdepth 2 -type d -name "2011_*_sync" | wc -l)
n_cam=$(find "$OUT" -mindepth 3 -maxdepth 3 -type d \( -name image_02 -o -name image_03 \) | wc -l)
log "kitti done: $n_drives drives (expect 156), $n_cam image_02/03 dirs (expect 310: drives 0225 and 0108 lack one camera upstream)," \
    "depth annotation train/val drives: $(ls "$OUT/official_depth_annotation/train" 2>/dev/null | wc -l)/$(ls "$OUT/official_depth_annotation/val" 2>/dev/null | wc -l) (expect 138/13)"
