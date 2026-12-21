#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Field depth labels for the OpenScene sweeps train index (2026-12-17; tools/index_export/field_depth.py): the keyframe
# MoGe-3 labels of CAM_F0 / L0 / R0 re-fitted to accumulated LiDAR, pixels the LiDAR does not support written as 0.
#   labels -> data/moge3/field_depth/openscene/<run>/<CAM>/<image>.png
#   index  -> $INDEX_DIR/geo/openscene_sweeps_field/train/<run>.pkl (other cameras: depth None), and
#             $INDEX_DIR/geo/openscene_sweeps_field_T18/train: symlinks to the runs openscene_sweeps_T18/train lists
#             (>= 18 depth keyframes), for pmt_openscene_full_sweeps_pamv_front3_lora_r128_outside_reproj_field.yaml.
# Masks: LiDAR support < MIN_BLEND (0.9); conflict with the LiDAR averaged in > MAX_CONFLICT (0.15); whole images that
# fail the quality filter (data/moge3/meta/moge_pred_filter_parquet/openscene_lvpgh_field.parquet: DVGT's per-image
# filter without its shift / valid-ratio / uv-std criteria, written by tools/index_export/quality_filter.py from DVGT's
# scores in data/moge3/meta/filter_scores/; 2026-12-18). Existing index copies are skipped; REEXPORT=1 rewrites them.
# CAMS overrides the cameras. CPU only,
# ~0.9 s per image per job; the per-run summary goes to $OUT/field_depth_log.jsonl.
source "$(dirname "$0")/common.sh"
SRC=$INDEX_DIR/geo/openscene_sweeps/train
OUT=$INDEX_DIR/geo/openscene_sweeps_field/train
T18=$INDEX_DIR/geo/openscene_sweeps_field_T18/train
SKIP=--skip-existing
[ "${REEXPORT:-0}" = 1 ] && SKIP=
OMP_NUM_THREADS=1 python tools/index_export/field_depth.py --index $SRC --out-dir $OUT \
  --label-root data/moge3/field_depth/openscene --cams ${CAMS:-CAM_F0,CAM_L0,CAM_R0} --min-blend ${MIN_BLEND:-0.9} \
  --max-conflict ${MAX_CONFLICT:-0.15} \
  --quality-filter data/moge3/meta/moge_pred_filter_parquet/openscene_lvpgh_field.parquet \
  --jobs $JOBS $SKIP
mkdir -p $T18
for f in $INDEX_DIR/geo/openscene_sweeps_T18/train/*.pkl; do
  n=$(basename $f)
  if [ -f $OUT/$n ]; then ln -sfn "$(realpath $OUT/$n)" $T18/$n; else echo "MISSING $n"; fi
done
echo openscene_sweeps_field train $(ls $OUT/*.pkl | wc -l), T18 $(ls $T18 | wc -l)
echo ALL_DONE
