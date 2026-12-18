#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Geo-split trees with the annotated 3D boxes as tracks (export_index.py --tracks, tools/index_export/tracks.py):
# $INDEX_DIR/geo/{av2,nusc_pitchz,waymo}_tracks/{train,val}/, the same logs as $INDEX_DIR/geo/{av2,nusc_pitchz,waymo}/
# (run export_geo.sh and PITCH_Z=1 export_nusc.sh first). Nothing else in the pickles differs.
# Separate trees: with outside_supervision on, PMTIndexDataset masks moving boxes in the outside frames whenever a
# pickle has tracks, so the trees the existing configs read stay as they were.
# AV2 logs of the official test split (103 of geo train, 19 of geo val) have no annotations and get tracks = {}.
source "$(dirname "$0")/common.sh"
OUT=$INDEX_DIR/geo

run() {  # run <source tree> <split> <logs per process> <exporter flags>
  export DST=$OUT/$1_tracks/$2 FLAGS="$4"
  mkdir -p $DST
  ls $OUT/$1/$2 | sed 's/\.pkl$//' | while read s; do [ -f $DST/$s.pkl ] || echo $s; done \
  | xargs -P $JOBS -n $3 sh -c '
    tmp=$(mktemp -d $DST/../.tmp_XXXX) &&
    $EXPORT $FLAGS --tracks --scenes "$@" --out-dir $tmp &&
    mv $tmp/*.pkl $DST/ || echo "FAILED $DST $*"; rm -rf $tmp' _
}
for split in train val; do
  run nusc_pitchz $split 25 "--dataset nusc --nusc-pitch-z"  # 25 scenes per process: loading the devkit is slow
  run av2 $split 10 "--dataset av2 --split auto"
  run waymo $split 10 "--dataset waymo"
done
for t in av2 nusc_pitchz waymo; do for split in train val; do
  echo ${t}_tracks $split $(ls $OUT/${t}_tracks/$split | wc -l) of $(ls $OUT/$t/$split | wc -l)
done; done
echo ALL_DONE
