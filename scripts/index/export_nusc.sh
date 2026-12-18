#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Every nuScenes v1.0-trainval scene (official split: 700 train / 150 val) -> $INDEX_DIR/nusc/<split>/<scene>.pkl.
# 25 scenes per process (loading the devkit tables is the slow part). Existing pickles are skipped. The
# geo-split nuScenes pickles are symlinks to these (export_geo.sh).
# PITCH_Z=1 writes $INDEX_DIR/nusc_pitchz/<split>/ instead, with the pitch-integrated ego z (export_index.py
# --nusc-pitch-z; nuScenes' own ego z is 0 everywhere). Nothing else in the pickles differs.
source "$(dirname "$0")/common.sh"
if [ "${PITCH_Z:-0}" = 1 ]; then TREE=nusc_pitchz FLAGS=--nusc-pitch-z; else TREE=nusc FLAGS=; fi
export TREE FLAGS
for split in train val; do
  mkdir -p $INDEX_DIR/$TREE/$split
  python -c "from nuscenes.utils import splits; print('\n'.join(splits.$split))" | while read s; do
    [ -f $INDEX_DIR/$TREE/$split/$s.pkl ] || echo $s
  done | xargs -P $JOBS -n 25 sh -c '
    tmp=$(mktemp -d $INDEX_DIR/$TREE/.tmp_XXXX) &&
    $EXPORT --dataset nusc $FLAGS --scenes "$@" --out-dir $tmp &&
    mv $tmp/*.pkl $INDEX_DIR/$TREE/'$split'/ || echo "FAILED nusc $*"; rm -rf $tmp' _
done
for split in train val; do echo $TREE $split $(ls $INDEX_DIR/$TREE/$split | wc -l); done
echo ALL_DONE
