#!/bin/bash
# Merged exports (--merge, dynamic layer, CAM_F0 video) of the 10 overfit10 OpenScene runs with the pa-multiview
# 3-front-camera fine-tune pmt-openscene-overfit10-sweeps-pamv-front3-lora-r128-outside-8ep (step 2000 = last), and
# optionally the released pa-multiview on the same 3 cameras, the run's baseline (CKPT=released).
#
# Inference matches the training contract: CAM_F0, CAM_L0, CAM_R0 (front_wide, cross_left, cross_right) at 504x280,
# T = 18, frame gap 500000 us, the sweeps index it trained on.
#
# Usage, from the repo root:
#   GPU=0 bash scripts/merge_openscene_front3.sh                 # fine-tune, all 10 runs
#   GPU=0 CKPT=released bash scripts/merge_openscene_front3.sh   # released pa-multiview zero-shot, same cameras
#   GPU=0 LOGS="2021.09.14.18.43.41_veh-45_00885_00952_0-133" bash scripts/merge_openscene_front3.sh   # one run
#   GPU=0 MOTION=learned bash scripts/merge_openscene_front3.sh   # dynamic motion from the model's learned velocity
#                                                                 # (default MOTION=none: the index's box tracks)
#   GPU=0 MODEL=pq-front CAMS=CAM_F0 CKPT=<pq-front .ckpt> RUN_ID=<id> bash scripts/merge_openscene_front3.sh
#                       # another profile and camera set (default pa-multiview on CAM_F0 CAM_L0 CAM_R0; 2026-12-17)
#   SKY=0 ...   # the released sky merge, without the default sky flags (below)
# Sky flags (user decision 2026-12-22: use both in sim exports). The default is SKY=1, which adds
#   --merge-sky-observed --merge-sky-carve --merge-sky-carve-frame-stride 2,
# the setting the merge diagnostic measured: +0.07 to +0.29 dB on 6/6 runs, pq-front step 2000, CAM_F0, single seed
# (outputs/merge_diag/sky_carve_pqfront/RESULTS.md). It is not measured on pa-multiview or on 3 cameras.
# Exports made before 2026-12-22 used the released merge.
# Launch detached on this shared machine:
#   GPU=0 setsid nohup bash scripts/merge_openscene_front3.sh > outputs/predict/merge_front3.log 2>&1 &
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sjy-inurec   # before set -u: conda's gxx (de)activate scripts read unset variables
set -euo pipefail
export CUDA_HOME=$CONDA_PREFIX TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions \
       PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${GPU:?set GPU=<index>; check nvidia-smi first}

RUN=pmt-openscene-overfit10-sweeps-pamv-front3-lora-r128-outside-8ep
CKPT=${CKPT:-checkpoints/training/$RUN/checkpoints/epoch=epoch=07-step=step=2000.ckpt}
INDEX=data/index/geo/openscene_sweeps/train
MOTION=${MOTION:-none}
MODEL=${MODEL:-pa-multiview}
case ${SKY:-1} in
  1) SKY_ARGS=(--merge-sky-observed --merge-sky-carve --merge-sky-carve-frame-stride 2) ;;
  0) SKY_ARGS=() ;;
  *) echo "SKY must be 1 (sky flags, default) or 0 (released sky merge), got: $SKY"; exit 1 ;;
esac
CAM_ARGS=(); for C in ${CAMS:-CAM_F0 CAM_L0 CAM_R0}; do CAM_ARGS+=(--camera-id "$C"); done
case $MOTION in
  learned) MOTION_ARGS=(--motion-source learned); SUFFIX=-learned ;;
  none|tracks) MOTION_ARGS=(--motion-source tracks); SUFFIX= ;;
  *) echo "MOTION must be learned or none (box tracks), got: $MOTION"; exit 1 ;;
esac
LOGS=${LOGS:-"2021.05.12.22.00.38_veh-35_01008_01518_0-169
2021.06.09.14.50.36_veh-26_01698_01771_0-144
2021.06.14.14.03.45_veh-38_02112_03169_1955-2100
2021.06.14.18.42.45_veh-12_01345_01523_181-352
2021.07.09.16.12.19_veh-26_06964_07035_0-141
2021.08.17.13.15.12_veh-45_00168_00302_0-143
2021.08.17.17.17.01_veh-45_00207_00594_0-160
2021.08.24.14.35.46_veh-45_00011_00162_0-154
2021.09.14.18.43.41_veh-45_00885_00952_0-133
2021.09.14.20.42.30_veh-45_00464_00579_0-229"}

if [ "$CKPT" = released ]; then
  export INSTANT_NUREC_RUN_ID=${RUN_ID:-openscene-overfit10-pamv-front3-released$SUFFIX}
  CKPT_ARGS=()
else
  [ -f "$CKPT" ] || { echo "checkpoint not found: $CKPT"; exit 1; }
  export INSTANT_NUREC_RUN_ID=${RUN_ID:-openscene-overfit10-pamv-front3-2000$SUFFIX}
  CKPT_ARGS=(--checkpoint "$CKPT")
fi
echo "run id $INSTANT_NUREC_RUN_ID  model $MODEL ${CAM_ARGS[*]}  checkpoint ${CKPT}  motion $MOTION  sky ${SKY_ARGS[*]:-released}  gpu $CUDA_VISIBLE_DEVICES"

for L in $LOGS; do
  echo "== $L $(date +%H:%M:%S)"
  python run_inference.py --model "$MODEL" "${CKPT_ARGS[@]}" \
    --index-path "$INDEX/$L.pkl" \
    "${CAM_ARGS[@]}" \
    --n-frames 18 --max-frame-gap-us 500000 --max-chunks 20 \
    --output-dir outputs/predict --n-gaussians 20000000 \
    --merge "${SKY_ARGS[@]}" --include-dynamic "${MOTION_ARGS[@]}" --render-video
done
echo "done $(date +%H:%M:%S) -> outputs/predict/$INSTANT_NUREC_RUN_ID/ply/<seq>/"
