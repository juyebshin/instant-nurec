# Fine-tuning Instant NuRec on PseudoMapTrainer data

Branch `pmt-finetune`. Goal: a feed-forward multi-view geometry model that works across sensor
rigs, whose Gaussians initialise RoGS road reconstruction in PseudoMapTrainer (PMT). Status as of
2026-11-19: single-dataset AV2 fine-tune done (section 2); multi-dataset fine-tune planned
(section 3).

## 1. What this branch adds

| File | Change |
| --- | --- |
| `instant_nurec/datasets/pmt_index.py` (new) | `PMTIndexDataset`: non-NCore logs from per-log index pickles (below). Same batch layout as `NCoreInstantNuRecDataset`: rig = ego, world = first camera's first context frame, global-shutter pinhole cameras, no cuboid tracks (unless `cuboid_tracks` is set, below). |
| `config_schema/dataset.py` | `PMTIndexDatasetConfig`. `index_paths` entries can be pickles or directories of pickles. |
| `training/data.py` | Builds `PMTIndexDataset` for that config. |
| `config_schema/dataset.py`, `datasets/mixture.py` | A `mixture` component may be a `PMTIndexDatasetConfig`, so datasets with different camera sets (AV2 7, nuScenes 6) mix in one run. |
| `config_schema/models.py`, `model/backbone/decoders.py` | `KelvinDPTDecoderConfig.n_semantic_classes: 5 \| 8`. `KelvinModelConfig.init_full_keep_heads`: fine-tune the released model, keeping its Gaussian head and affine post-processing. |
| `primitives/kelvin_primitive.py` | `KelvinSemanticClass` gains LANE 5, CROSSWALK 6, BOUNDARY 7. With them, ROAD means road surface without paint. |
| `training/system.py` | `_widen_semantic_head`: a released 5-class head is widened to 8. LANE and CROSSWALK start from the ROAD row, BOUNDARY from the OTHERS row, all with bias −2 so the argmax at step 0 is unchanged. |
| `training/losses.py`, `utils/batch.py` | Optional `CameraFrameLabels.semantic_class` (255 = ignore). When set, it is the semantic-loss target instead of the class implied by the ray flags. EGO pixels stay EGO. |
| `configs/training/pmt_av2_smoke.yaml`, `pmt_av2_pilot.yaml` (new) | One-step smoke config and the 2-epoch AV2 pilot. |
| `configs/training/pmt_av2_nusc.yaml`, `pmt_av2_nusc_smoke.yaml` (new) | AV2 + nuScenes fine-tune with 504×280 supervision, and its smoke at the same contract. |
| `configs/training/pmt_geo_av2_nusc_waymo.yaml`, `pmt_geo_waymo_smoke.yaml` (new) | AV2 + nuScenes + Waymo on the geo splits PMT and mapnn use (§3), and a smoke of the Waymo path. |
| `config_schema/dataset.py`, `datasets/pmt_index.py` | `PMTIndexDatasetConfig.semantic_remap` (default empty): class → class, composed onto the index's 8-class `semantic_lut`. `{5: 3, 6: 3, 7: 0}` trains the released 5-class head (2026-11-22). |
| `datasets/pmt_index.py`, `training/losses.py`, `config_schema/train.py` | Index cameras with lens `distortion` (undistorted on load), a separate `depth_grid` and (OpenScene) `seg_grid`; the semantic loss is skipped, not NaN, on a batch with no mask; `loss.background_requires_semantics` (default off). |
| `config_schema/dataset.py`, `datasets/pmt_index.py` | `PMTIndexDatasetConfig.cuboid_tracks` (default off, 2026-11-23): an index's annotated boxes (`tracks`) become cuboid tracks as in `NCoreInstantNuRecDataset._compute_cuboid_tracks`, which turns on the upstream motion supervision (`primitive_velocity`) and box-driven dynamic layers. |
| `configs/training/pmt_openscene_motion.yaml`, `pmt_openscene_motion_smoke.yaml` (new) | OpenScene-only fine-tune on its geo split with the motion head supervised by the boxes, and its smoke. |
| `cli.py`, `model/__init__.py`, `model/system.py`, `datasets/datamodule.py`, `datasets/pmt_index.py`, `config_schema/{dataset,predict}.py`, `predict/{export_ply,export_cameras,render_preview}.py` | `run_inference.py --index-path` (2026-11-24): index logs through the NCore predict path (chunking, merge, PLY / sky / dynamic export, preview, video); `--checkpoint` runs a `.pth` or a fine-tune's Lightning `.ckpt`. Index runs also write `.cameras.npz` and a per-Gaussian `semantic_class` PLY attribute. NCore runs are unchanged. Details below. |
| `tools/index_export/`, `scripts/index/` (new, 2026-11-25) | The index exporter and its batch scripts, moved from PMT (logic unchanged; runs in `sjy-inurec`); the semantic LUT as a table. The index tree is `data/index/`. |
| `tools/viewer.py` (new) | nerfstudio-style viser viewer of an exported scene, rendered on the GPU with the model's 3DGUT renderer. |

**Index pickles.** Step by step from raw downloads: `docs/prepare_data.md`. These are written by
`tools/index_export/export_index.py` (README there) into
`data/index/`, with the batch scripts in `scripts/index/`. The exporter handles AV2, nuScenes, (2026-11-21)
Waymo and (2026-11-23) OpenScene. Until 2026-11-25 it was PMT `RoGS/scripts/inurec_finetune_index.py`, run in
`sjy-rogs`, and the tree was PMT `RoGS/output/inurec_finetune/index` (now a symlink to `data/index`). The move
changed no pickle: all 4646 in use were re-exported with the moved code and compared field by field; they are
identical except OpenScene box rotations, which differ by ≤ 4.4e-16 (numpy 1.26 vs 1.24).

```
cameras: {name: {K, wh, T_cam_ego}}             # OpenCV camera frame
rig: {timestamps_us, T_ego_world}               # ego pose at every image timestamp
frames: {name: [{t_us, img, seg, depth}, ...]}  # every image; seg / depth may be None
semantic_lut: (256,) uint8                      # Mapillary Vistas v2 id -> KelvinSemanticClass, 255 = ignore
# optional per camera (Waymo): distortion {K, D, wh}  -> img files are raw, undistorted onto K / wh on load
#                              depth_grid {K, wh}     -> the depth files' own pinhole grid, resampled onto K / wh
# optional (OpenScene): tracks {id: {label, dims (l, w, h), timestamps_us, T_box_world}}  -> annotated 3D boxes
```

**Labels.**
- **Depth:** LiDAR-aligned MoGe-3 depth made by DVGT's pipeline, copied 2026-11-21 to this repo's
  `data/moge3/align_depth` with its labeling code in `tools/moge_labels/` (README there: provenance, data
  layout). Index pickles reference only `instant-nurec/data/` (symlinks to the datasets and Mask2Former
  outputs, plus that copy); pickles exported earlier were rewritten by `logs/rewrite_index_paths.py`.
  It is stored as log-encoded uint16 camera-z PNGs and converted to ray distance in
  `pmt_index.read_log_depth` / `z_to_ray_distance`.
- **Normals:** derived from that depth in `KelvinInstantNuRec.prepare_context` (`model/kelvin.py`),
  so the `primitive_normal` loss is active.
- **Semantics:** M2F Mapillary-v2 masks from the RoGS label dirs, mapped to the 8 classes. AV2 and
  nuScenes have them. Waymo masks come from PMT `Mask2Former/demo/inference_waymo.py` (in progress
  2026-11-21) into `PMT/data/m2f_infer_waymo/<segment>/seg_<camera>/<t_us>.png`, predicted on the raw
  distorted jpgs; the loader undistorts them nearest-neighbour onto the image grid. Until a segment's
  masks exist (then `scripts/index/export_geo.sh` with `REEXPORT_WAYMO=1`), its frames carry `semantic_class` 255.
- **Coverage:** depth exists only on 2 Hz keyframes. `context_requires_depth` draws context
  frames from those.

AV2 index: 695 logs with MoGe-3 depth, split 491 / 101 / 103 into train / val / test under
`data/index/av2/{train,val,test}` (list: `scripts/index/av2_logs.txt`). Test is held out. These 695
are exactly the AV2 geo-train logs. DVGT added depth for the other 305 logs on 2026-11-20 (same 2 Hz
keyframes), so all 1000 AV2 logs now have it; `export_av2.sh` still exports only the listed 695, because
`pmt_av2_pilot.yaml` and `pmt_av2_nusc.yaml` read these directories whole.

nuScenes index (2026-11-20, `logs/export_nusc_all.sh`): the official v1.0-trainval split, 700 train / 150 val
scenes under `.../index/nusc/{train,val}`. Every keyframe has MoGe-3 depth (DVGT's filter lists keep all
34,149) and every frame, sweeps included, has an M2F mask. 6 cameras at 1600×900, ~40 depth keyframes per
camera per scene.

Waymo index (2026-11-21): `data/waymo_ns` → `/home1/irteam/data/waymo_ns`, converted by DVGT (moved out of DVGT
`public_datasets/` 2026-11-21; nerfstudio layout, 1000 segments, 5 cameras
at 10 Hz) with DVGT's MoGe-3 depth on every 5th frame (2 Hz; 35–40 per camera per segment). Three things
differ from AV2 / nuScenes:
- **Lens distortion** (k2 ≈ −0.3). The images are undistorted on load onto
  `cv2.getOptimalNewCameraMatrix(alpha=0)`, which keeps the full raw frame with no black border.
- **Depth on DVGT's own grid.** DVGT undistorts, resizes and crops around the principal point, then
  resizes back to the raw aspect, so its pixels are anisotropic (side cameras fx 756 vs fy 1364). The
  exporter reproduces that grid with DVGT's own functions and asserts it matches the PNG size; the loader
  resamples depth onto the image grid. The side cameras' principal point sits high (cy ≈ 240 of 886), so
  their depth covers only the upper ~55% of the frame; the lower band, mostly near road, has no depth.
- **Poses.** Ego = the vehicle pose at the frame timestamp (waymo_ns gives all cameras the lidar
  timestamp) times the static extrinsic. waymo_ns also stores a per-image camera pose, which differs from
  this by up to 0.2 m on the segment checked (rolling shutter / trigger time). DVGT aligns its depth with the
  same static-extrinsic convention. Rolling shutter is not modelled.
Checked on one segment: depth overlaid on the undistorted images lines up at pole, tree, car and wall edges.

Geo-split tree (2026-11-21, `scripts/index/export_geo.sh`): `.../index/geo/{av2,nusc,waymo}/{train,val}`, from the
"near" lists, copied to `configs/splits/geo_near/` (README there: PMT's AV2 / nuScenes lists, identical to
mapnn's, and mapnn's Waymo list, commit 8ef6637). AV2 695 / 150; nuScenes 554 / 99 (the lists name
657 / 124, but 103 / 25 of those scenes are from the official test split, which has no MoGe depth); Waymo
700 / 151. AV2 geo-train and nuScenes are symlinks to the pickles above; geo-test is not indexed.

OpenScene index (2026-11-23, `scripts/index/export_openscene.sh`, for `pmt_openscene_motion.yaml`): `data/openscene` →
`/home1/irteam/data/openscene` (NAVSIM log pickles, 2 Hz, 8 cameras at 1920×1080). The unit is a geo-split run
`<log>:<first>-<last>` (mapnn's OpenScene "near" list, copied to `configs/splits/geo_near/openscene`; runs cut
logs, ≥ 70 m between train and val frames), one pickle per run; runs under 8 frames are not exported, leaving
443 train / 307 val runs. 32 runs drop a frame or two (1.0 / 1.5 s gaps); the sampler steps over them.
- **Depth:** DVGT's MoGe-3 (`moge3_vitl`) labels of the 240 "lvpgh" logs (140 Pittsburgh, 100 Las Vegas), on
  every frame and camera, hard-linked into `data/moge3/align_depth/openscene` (no extra disk). DVGT's quality
  filter for them was still running; the index takes every label file. Lens distortion (k1 = −0.36) and the
  depth grid are handled as for Waymo (DVGT `open_scene_loader.py`, num_tokens 2500); the reproduced grid
  equals the intrinsics DVGT stored for each image.
- **Masks:** from PMT `Mask2Former/demo/inference_openscene.py` (being rerun 2026-11-24) into
  `data/m2f/openscene/<log>/seg_<CAM>/<token>.png` (symlink to PMT `data/m2f_infer_openscene`), Vistas v2 ids.
  The exporter reads each camera's mask grid off its first mask: raw size (1920×1080) = predicted on the raw
  image, undistorted on load as for Waymo; 846×476 = predicted on DVGT's MoGe image, so the camera gets
  `seg_grid` (= `depth_grid`) and the loader resamples masks like depth (255 outside DVGT's crop, ~7% of the
  frame). Any other size fails the export. The MoGe-grid case was checked on one run from the first mask pass
  (masks line up with the undistorted images at cars, poles, kerbs and paint). The index picks masks up on
  re-export (`REEXPORT=1 scripts/index/export_openscene.sh`).
- **Boxes:** NAVSIM `anns` (x, y, z, l, w, h, yaw in the lidar frame, which equals the ego frame here, plus
  `track_tokens`), stored per track as box → world poses. Checked on one run: lifted MoGe-3 points fall inside
  the vehicle boxes 1.6–1.9× more often with the true yaw than with yaw + 90°, so boxes, calibration and
  poses agree.

**Inference on index logs (2026-11-24).** `run_inference.py --index-path` takes index pickles (or
directories of them) instead of `--ncore-path` and runs them through the same predict path:
- Each log is cut into sequential chunks that cover it (`AdaptiveSequentialFrameBatchSampler`, as for NCore
  clips). Every image is a context candidate; labels are not read.
- One dataloader batch holds every chunk of one log, so `--merge` always merges the whole log.
- Chunk merge, voxelisation, and the PLY / `.sky.npz` / `.dynamic.npz` export are the NCore ones.
  `--render-preview` and `--render-video` work through a pinhole branch in `render_composited_frame`
  (before this, those renders were F-theta only). `--render-video` renders every frame of the first camera
  in the log; checked on the Waymo val log below (198 FRONT frames, 10 fps, 19.8 s). Since 2026-11-25, when
  `--max-chunks` truncates the log the video stops at the end of the last reconstructed chunk (a warning names
  the frame count and the `--max-chunks` for the whole log); before, it raised and wrote no video.
- Cameras default to all of the index's cameras in its order, which is the fine-tune's order, at any count.
  The released model's 1 / 3 / 5 camera check applies to NCore input only.
- OpenScene boxes become cuboid tracks, so `--motion-source tracks` uses them. The other datasets have no
  boxes, so their dynamic layer is the MOVABLE pixels with learned motion.
- Since 2026-11-25 `--index-path` sets `track_dynamic_any_chunk`: a box that is DYNAMIC (travel > 1.5 m in the
  chunk's window) in any chunk of the log is DYNAMIC in every chunk. Before, a vehicle stopped in one chunk went
  to that chunk's static layer, and the merge's frustum ownership, which is spatial only, dropped it wherever a
  later chunk saw the spot from closer after it had left. A stopped bus (OpenScene
  `2021.09.14.18.43.41_veh-45_00885_00952_0-133`, 27.5–31.0 s) was missing from the video until it drove off. The
  field is off by default, so training configs are unchanged.
- The world is moved to the log's first rig pose; OpenScene's UTM coordinates (~4e6 m) would lose ~0.3 m to
  float32. `.cameras.npz` stores the offset (`world_origin`; dataset world = PLY + `world_origin`) next to
  every context camera's pose and K, for the viewer.
- `--n-frames` (default 18) and `--max-frame-gap-us` (default 750000) set the chunking. The PMT
  fine-tunes trained with 8 and 500000. At OpenScene's 2 Hz, the 500000 gap makes the sampler repeat a frame
  in about half the chunks, as the NCore sampler does on sparse clips.
- `--checkpoint` works with either input. It loads a weights-only `.pth` or a Lightning `.ckpt`, and reads
  the semantic head width (5 / 8) from the weights.

```bash
INSTANT_NUREC_RUN_ID=geo-2576 CUDA_VISIBLE_DEVICES=0 python run_inference.py --model pa-multiview \
  --index-path data/index/geo/waymo/val/10226164909075980558_180_000_200_000.pkl \
  --checkpoint checkpoints/training/pmt-geo-av2-nusc-waymo-2ep/checkpoints/last.ckpt \
  --n-frames 8 --max-frame-gap-us 500000 --max-chunks 12 --output-dir outputs/predict \
  --merge --include-dynamic --render-preview
CUDA_VISIBLE_DEVICES=0 python tools/viewer.py outputs/predict/geo-2576/ply/<seq>/<seq>.ply --port 8080
```

**Viewer.** `tools/viewer.py` serves a viser page on `127.0.0.1:<port>`; from another machine, use
`ssh -L 8080:localhost:8080 <host>`. Like nerfstudio's viewer, each view is rendered here and streamed to the
page: a reduced size while the camera moves, then full size once it rests.
- Renderer: gsplat 3DGUT with calibrated pinhole rays, the call the model's preview uses. Its render of a
  context camera matches the `--render-preview` PNG at 50.4 dB PSNR (AV2 val log, step 2576).
- Render modes: rgb (over the sky cubemap, through the chosen camera's ISP affine), rgb without sky, semantic
  class, depth and opacity.
- Controls: per-class visibility, the dynamic layer at a time slider (with play), and context-camera frustums.
  Clicking a frustum looks through that frame, setting its pose, FoV, time and ISP camera.
- Ego trajectory: `.cameras.npz` carries the rig poses the chunks were built on (`ego_T_world`,
  `ego_timestamps_us`, PLY frame; exports from 2026-11-24 on). The viewer draws them as a line, with the part
  up to the time slider highlighted. The ego at that time is a box + axes; the box is a nominal 4.6 × 1.9 ×
  1.6 m car, 1.4 m ahead of the ego origin (rear axle on the ground). Older files fall back to the first
  camera's path.
- Semantic colours need the `semantic_class` attribute, which `--index-path` runs write. NCore PLYs carry only
  road / sky masks.
- Cost per view (2026-11-24, OpenScene scene, 2.0 M static + 8.7 M dynamic Gaussians, shared H200): render,
  readback and JPEG take 10–20 ms. A frame is 22 kB moving (480 px) and 95 kB refined (1280×720). The
  bottleneck was the depth image viser composites frustums with: a lossless PNG of 2 MB per 1280×720
  frame (~20× the JPEG), 40 ms to encode, then the transfer and the browser's decode. It is now off by
  default ("frustums behind geometry"), and when on it goes with refined frames only. The Gaussian set
  (class filter + dynamic layer at the current time) is cached between frames. No distance or occlusion
  culling: gsplat already skips off-screen Gaussians and stops each pixel once it is opaque, so culling would
  lose far geometry for little gain.
- `viser` 1.1.1 was pip-installed into `sjy-inurec` on 2026-11-24. It is not in `pyproject.toml` / `uv.lock`.
- The viewer sets the gsplat JIT toolchain itself: the repo build cache, the env's `CUDA_HOME`, `bin/` on
  PATH, and the env's `CC` / `CXX` / nvcc `-ccbin`, as `conda activate` sets them. With `CXX` unset, torch
  writes `cxx = c++` and nvcc falls back to a `gcc` this machine lacks. Ninja then sees changed compile
  commands, so it rebuilds and fails (`gcc: No such file or directory`).

**ffmpeg (2026-11-24).** `--render-video` needs ffmpeg with libx264 on PATH. `conda install -c conda-forge
ffmpeg` fails in `sjy-inurec`: the `gdk-pixbuf` post-link script picks up the env's cross-compiler activation
and looks for `ld.gold` in the base env. The rollback also deletes `conda-meta/history`, which was recreated
(with a note) after each attempt. The env's ffmpeg is instead the static build from pip `imageio-ffmpeg`
0.8.1 (ffmpeg 9.0.2, libx264), linked as `bin/ffmpeg`.

**Environment.** `sjy-inurec` alone. Since 2026-11-20 it carries its own gsplat JIT toolchain (conda
`cuda-nvcc` 12.8, `gxx_linux-64` 11.4); until then it borrowed `sjy-mapnn`'s. From the repo root:

```bash
conda activate sjy-inurec                      # sets CC / CXX to its gcc 11.4
export CUDA_HOME=$CONDA_PREFIX TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_USE_COMM_NONBLOCKING=0 NCCL_COMM_BLOCKING=1   # multi-GPU: without these DDP hangs at random steps
INSTANT_NUREC_RUN_ID=<run> CUDA_VISIBLE_DEVICES=<gpu> instant-nurec-train --config configs/training/pmt_av2_pilot.yaml
```

`scripts/train_pmt_av2_nusc.sh` wraps this for the AV2 + nuScenes run and writes checkpoints and the
console log under `checkpoints/training/` in this repo. (The AV2 pilot configs still write to the PMT
output directory, where the pilot's checkpoints are.)

## 2. AV2 pilot (`pmt_av2_pilot.yaml`, run `pmt-av2-pilot-2ep`)

**Setup.**
- Released `instant_nurec_pa_multiview_1.1.0.pth`, encoder unfrozen, 8-class head.
- Context: T=8 frames × 7 ring cameras at 504×280, 0.5 s apart.
- Supervision: 1 random frame per camera plus the context frames (`include_context_frames`), at
  252×140. Full 504×280 supervision ran out of memory at ~36 GB on the shared GPU.
- Render phase from step 0. lr 2e-5 (1/5 of upstream, because the encoder is unfrozen), warmup 500.
- 2 epochs × 4910 steps at batch 1. Peak ~25 GB, ~11 s/step on a shared H200 (~30 h).

**Run.**
- Finished all 9,820 steps. Final val PSNR 22.99 (22.72 after epoch 1).
- Outputs in `PseudoMapTrainer/RoGS/output/inurec_finetune/runs/pmt-av2-pilot-2ep`.

**Known issues.**
- **Final weights not saved.** `last.ckpt` holds step 9000, not 9820. `make_checkpoint_callback`
  (`training/run.py`) uses `every_n_train_steps` with `save_last`, which never saves at train end,
  so up to `save_every_n_train_steps − 1` steps are lost. The LR schedule moves only per epoch
  (`current_epoch / max_epochs`), so those were full-rate steps. **Fixed 2026-11-20**
  (`_StepCheckpoint`: also saves the final step; verified on a 4-step DDP run saving every 3).
- **Sky head (`sky.*`) is trained from scratch.** It is the render background
  (`training/renderer.py`) and reads `encoded_latent` without detach. Released inference builds an
  observed-sky cubemap instead. Left as is.
- **Lane and crosswalk classes are rare.** At step 9000, LANE is argmax on 0.4–1.1% of pixels and
  CROSSWALK on ≤ 0.1%. At step 1000 neither class was ever argmax.

### Evaluation (all on logs outside the 695 training/val/test logs, or in val)

**Road test** (PMT `RoGS/scripts/inurec_road_run.py` + `inurec_road_test.py vis`). ROAD-surface
Gaussians from T=8 windows over a whole log, against the LiDAR road in a 0.1 m BEV grid. dz is the
median height error vs LiDAR. Log 7fab is in no PMT split; 02678d04 and 0b5142c1 are in val.

| Log | Model | dz | median \|dz\| | IoU |
| --- | --- | --- | --- | --- |
| 7fab | zero-shot | +0.66 m | 0.66 | 0.485 |
| 7fab | step 1000 | −0.07 m | 0.07 | 0.608 |
| 7fab | step 9000 | −0.02 m | 0.025 | 0.584 |
| 02678d04 | MoGe-3 labels | −0.01 m | 0.038 | 0.500 |
| 02678d04 | zero-shot | +0.66 m | 0.66 | 0.455 |
| 02678d04 | step 1000 | −0.06 m | 0.06 | 0.503 |
| 02678d04 | step 9000 | +0.01 m | 0.027 | 0.488 |
| 0b5142c1 | MoGe-3 labels | −0.00 m | 0.026 | 0.665 |
| 0b5142c1 | zero-shot | +0.59 m | 0.60 | 0.535 |
| 0b5142c1 | step 1000 | −0.03 m | 0.06 | 0.689 |
| 0b5142c1 | step 9000 | +0.03 m | 0.039 | 0.652 |

- **Height:** step 9000 reaches the MoGe-label level.
- **Coverage:** IoU is 2–4 points below step 1000. The road pixel share is unchanged, so the loss
  is in where road points land, not in the semantics. Likely cause (2026-11-22, §3 "Class BEV and boundary
  in the road test"): the GT includes LiDAR boundary-labelled points. Against GT road surface only, step
  9000 beats step 1000 on all 3 logs.

**Next-frame render** (mapnn `tools/analysis_tools/inurec_render_eval.py --ckpt`).
- Data: 100 AV2 samples from 150 logs, none of them among the 695 PMT logs.
- Method: render the 8-frame context's static Gaussians into the held-out next frame (+0.5 s).
- Score: static pixels; PSNR / SSIM / LPIPS.

| | zero-shot (fixed crop) | step 9000 |
| --- | --- | --- |
| rendered next frame | 15.52 / 0.469 / 0.571 | 19.43 / 0.624 / 0.357 |
| copy previous frame ("hold") | 17.07 / 0.454 / 0.336 | 17.14 / 0.457 / 0.335 |
| re-render newest input | 16.57 / 0.529 / 0.509 | 22.41 / 0.725 / 0.286 |

- The rendered next frame now beats hold on PSNR (+2.3 dB) and SSIM. Zero-shot was −1.55 dB behind.
- LPIPS still favours hold.
- Hold differs between the columns because the static mask is each model's own semantic head.

**Visualisations.** Per camera: input, depth, LiDAR depth, semantic and normal, plus BEV and PLY.
- Step 9000: `PseudoMapTrainer/RoGS/output/inurec_road/av2_ft9000/{vis,render}/png`.
- Zero-shot with the fixed crop: `.../inurec_road/av2/vis/png`.
- Script: `.../inurec_road/ft9000_vis.sh`.

**Train/inference contract check.** Same frames, same checkpoint: the training path and the
road-test input path agree. Median predicted / label distance on road is 1.020 vs 1.013.

**Input-crop bug (fixed 2026-11-19).** The aspect-crop branches in the road-test and mapnn
`prepare_view` were swapped. With the `min()` clamp, the result was no crop at all, so images were
resized anisotropically to 504×280:

| Dataset | Squash |
| --- | --- |
| AV2 ring | 1.36× |
| AV2 portrait front | 2.38× |
| Waymo | 1.20× |
| HRDX | 1.16× |
| nuScenes | 1.01× |

Training's `CameraSubsampler` was never affected. All numbers above use the fix. The earlier
"−0.47 m overshoot" after fine-tuning was this bug.

## 3. Plan: multi-dataset fine-tune across sensor rigs

**Objective.** One feed-forward geometry model whose metric depth scale and shape hold on rigs it
was not trained on.

**Why.**
- Zero-shot, the released model's scale error depends on the rig. The AV2 fine-tune fixed AV2 only.
- Zero-shot results (mapnn `docs/instant-nurec-backbone-study.md`, fixed crop; median xy error
  vs LiDAR at 10–20 m, T=1 / T=8, and median predicted / LiDAR range):

  | Rig | Instant-NuRec zero-shot | range ratio | MoGe-3 control (T=1) |
  | --- | --- | --- | --- |
  | AV2 (7 ring, portrait front) | 3.93 / 2.78 m | 0.70 / 0.79 | 0.85 m |
  | nuScenes (6 cams) | 4.20 m | — | 1.07 m |
  | Waymo (5 cams) | 6.91 / 6.97 m | 0.47 | 0.60 m |
  | HRDX | 1.91 / 1.60 m | 1.01 | 1.20 m |

- With a per-camera scale correction the AV2 error is 1.89 m, as it was before the crop fix. The
  crop bug therefore moved the depth scale, not the shape: the scale moves with focal length and
  aspect, which a single-rig fine-tune never varies.

**What already supports it.**
- **The model has no fixed camera slots.** `camera_idxs` only groups each camera's frames for the
  per-camera affine token (`model/post_processing.py`). Any camera count works without
  architecture changes.
- **Upstream trained multiview with a random 1/3/5-camera, 12/16/18-frame curriculum.** That
  curriculum is not in this repo (`docs/TRAINING.md`).
- **The labels are shared with DVGT.** DVGT's LiDAR-aligned MoGe-3 depth already exists for:

  | Dataset | Aligned MoGe-3 depth | M2F semantics |
  | --- | --- | --- |
  | AV2 | 695 logs | yes |
  | nuScenes | keyframes | yes |
  | DDAD | 150 scenes | no |
  | KITTI | 5 date folders; 74.7k frames in the filtered train list | no |
  | OpenScene | 9 entries | no; completeness unchecked |

  DVGT's filtered annotation lists: `data/moge3/meta/moge_pred_filter_parquet` (copied from DVGT for AV2,
  nuScenes and Waymo).
- **Waymo and HRDX have no aligned MoGe-3 labels here.** That makes them natural held-out rigs,
  and mapnn's `inurec_zeroshot_diag.py` already scores them against LiDAR.

**Design.**
1. **Data.**
   - Extend the PMT exporter to DDAD, then KITTI and OpenScene if their labels are complete. Keep
     `PMTIndexDataset` as the single loader, since its training contract is checked.
   - Mix datasets with per-dataset weights.
   - Borrow only DVGT's `DynamicBatchSampler` (`dvgt/datasets/sampler.py`) idea: per batch, a random
     camera count, frame count and aspect ratio under a fixed image budget. Not its parquet loader.
2. **Augmentation.** Random crop and scale with focal-length jitter (DVGT: fx/fy 0.8–1.2, pixel
   aspect 0.8–1.0) and a varying output aspect. This targets the focal/aspect sensitivity directly.
3. **Losses.**
   - Distance, distance-gradient, normal and render losses on every dataset.
   - Semantic loss only where M2F masks exist (AV2, nuScenes). Elsewhere the target is 255, which
     the loss already ignores.
4. **Initialisation.** The step-9000 AV2 checkpoint or the released weights (open, below).
5. **Prerequisite.** Save on train end (the `last.ckpt` gap above).

**Success criteria.**
- **Held-out Waymo and HRDX:** range ratio within ±5%, and the 10–20 m error approaches the MoGe-3
  control (0.60 / 1.20 m).
- **In-domain:** no regression vs step 9000 on the AV2 road test and the AV2 mapnn read.
- **Renders:** next-frame render stays above hold.

**Feasibility pass, before any long run.**
1. Export DDAD indexes, then a smoke test with DDAD alone (6 cameras, 1936×1216).
2. Verify that the training path accepts a varying camera count and aspect from step to step.
   The pilot always used 7 cameras at 504×280.
3. Run a short AV2 + nuScenes + DDAD probe for peak memory and s/step.

**AV2 + nuScenes, before DDAD (2026-11-20, `pmt_av2_nusc.yaml`).** Same recipe as the pilot except the
two-dataset mixture (4,910 AV2 + 4,900 nuScenes samples per epoch) and supervision at the 504×280
profile resolution instead of 252×140. Val: a fixed draw of 25 AV2 val logs + 25 nuScenes val scenes, so
its `val/psnr` is not comparable to the pilot's.
- Smoke (`pmt_av2_nusc_smoke.yaml`, GPU 0 unshared): both camera sets train at batch 1, so the camera
  count varies from step to step (7 ↔ 6) with no code change. Aspect stays 504×280; varying aspect is
  still unverified. Every loss finite (velocity skipped: no tracks). Resume from a mid-epoch checkpoint
  reproduces the same losses and crosses the epoch boundary. Peak ~50 GB (nvidia-smi).
- Throughput probe (full config, 16 workers, 30 steps): 7.8 s/step including start-up, so 2 epochs
  (19,620 steps) ≈ 42 h on one unshared H200.
- Launch: `scripts/train_pmt_av2_nusc.sh` (sets the NCCL blocking env below; `GPUS` overrides the
  default 0,1,2,3). Config: 4 GPUs × batch 2 (total 8), lr 5.7e-5 (the pilot's 2e-5 × √8), 1,227 steps /
  epoch. Measured so far: 2 GPUs × batch 1 on free GPUs 8.7 s/step (~51 GB); batch 2 peaks ~80 GB per GPU;
  s/step at batch 2 not measured.
- **4-GPU DDP hung intermittently; fixed by blocking NCCL comms (2026-11-20).** Without the fix the full
  config on GPUs 0–3 hung in 6 of 7 runs, at a random step and rank. Native stacks (py-spy) of the stuck
  rank: its main thread blocked inside NCCL's own enqueue (`ncclCommGetAsyncError` → `ncclGroupJobComplete`,
  the non-blocking-communicator path) on a tiny per-step collective; the other ranks wait for it. NCCL's
  per-op log shows identical collective sequences on all ranks, and `TORCH_DISTRIBUTED_DEBUG=DETAIL` found no
  mismatch. Not the cause: NVLS, `expandable_segments`, the pin-memory thread. **Fix:** launch with
  `TORCH_NCCL_USE_COMM_NONBLOCKING=0 NCCL_COMM_BLOCKING=1`; 2 of 2 runs then completed 60 steps on 4 GPUs.
  Side finding: `model/backbone/sky.py:140` builds a buffer on `torch.device("cuda")` in `__init__`, so
  every rank opens a ~600 MB context on GPU 0.
- **4-GPU throughput is poor here:** 24.6 s/step at batch 4 (6.2 s/sample) vs 7.8 s/sample on one GPU,
  with GPU 3 shared with another user's job (80–100% util). Two epochs ≈ 34 h on 4 GPUs vs ≈ 42 h on 1.
- **Per-GPU batch > 1 (2026-11-20).** A batch must share its context image count (AV2 56, nuScenes 48),
  so a mixture with `train_batch_size` / `val_batch_size` > 1 uses `GroupedSkipBatchSampler`
  (`training/data.py`): one component per batch, the batch list a function of (seed, epoch), dealt
  `rank::world` with padding so every rank runs the same steps. Batch 1 keeps the old sampler. Peak
  (nvidia-smi): 1/GPU ~50 GB; 2/GPU 80.1 GB on AV2 alone, ~70 GB for a nuScenes batch; 4/GPU ~140 GB
  (extrapolated, ~30 GB per sample), which does not fit. 2/GPU is at the limit for 80 GB cards.
  Verified: unit tests (`tests/test_grouped_batch_sampler.py`) and a 2-GPU × batch-2 mixture smoke.
- Resume edge case: a checkpoint written on an epoch's last batch resumes into the next epoch with the
  batch cursor still at the end, and that epoch trains no steps (`training/data.py` `SkipBatchSampler`).
  Not hit when the epoch length is not a multiple of `save_every_n_train_steps`.
- **Result (run `pmt-av2-nusc-2ep`, 2026-11-20 16:59 → 11-21 23:14, GPUs 0–3, instant-nurec `24f1a8b`).**
  Both epochs completed (2,454 steps, ~45 s/step, about 19.6k samples). The final step is saved
  (`checkpoints/training/pmt-av2-nusc-2ep/checkpoints/epoch=epoch=02-step=step=2454.ckpt`). `val/psnr`:
  20.85 after epoch 1, 21.56 after epoch 2. Evals on step 2454, with the step-9000 protocol and the same
  scripts (unchanged since; PMT `9e6eee3`, mapnn `ede8699`; sha256 in
  `RoGS/output/inurec_road/av2nusc_2ep_run.log`). Single seed, three road-test logs. **Confounded vs the
  pilot:** data mix, batch 8 vs 1, and steps all differ.

  | road test | dz | median \|dz\| | IoU | IoU ≤ 15 m |
  | --- | --- | --- | --- | --- |
  | 7fab: step 9000 → AV2+nuS | −0.018 → −0.026 | 0.025 → 0.031 | 0.584 → 0.578 | 0.505 → 0.500 |
  | 02678d04 | +0.008 → −0.005 | 0.027 → 0.031 | 0.488 → 0.486 | 0.504 → 0.496 |
  | 0b5142c1 | +0.029 → −0.006 | 0.039 → 0.032 | 0.652 → 0.670 | 0.506 → 0.517 |

  | next-frame render, static (PSNR / SSIM / LPIPS) | step 9000 | AV2+nuS 2454 |
  | --- | --- | --- |
  | rendered next frame | 19.43 / 0.624 / 0.357 | 18.75 / 0.582 / 0.308 |
  | copy previous frame ("hold") | 17.14 / 0.457 / 0.335 | 17.13 / 0.456 / 0.335 |
  | re-render newest input | 22.41 / 0.725 / 0.286 | 22.19 / 0.736 / 0.209 |

  - **Road height:** stays at the MoGe-label level.
  - **Road IoU:** within about a point of step 9000, and still below step 1000. The open IoU drop is
    unchanged.
  - **Render:** the rendered next frame loses 0.7 dB PSNR, but its LPIPS now beats hold (0.308 vs 0.335);
    at step 9000 LPIPS still favoured hold.
  - **Semantic share on 7fab:** CROSSWALK is argmax on 0.6% of pixels, against 0.1% at step 9000.

  Outputs: `RoGS/output/inurec_road/av2nusc_2ep/{vis,render}` and `labelcheck/<log>/av2nusc_2ep`.
- **Class BEV and boundary in the road test (2026-11-22).** Scripts `RoGS/output/inurec_road/cls_bev_run.sh` and
  `cls_bev_lidar_run.sh`.
  - **What the scripts save now.** `inurec_road_run.py` also keeps BOUNDARY Gaussians (8-class head), with
    a per-Gaussian `cls`.
  - **Visualisations.** The RGB BEV shows road surface plus boundary. `vis --rogs-dir <RoGS scene dir>`
    writes `road_bev_cls_*.png`:
    - the Gaussians' road / lane / crosswalk / boundary (opacity-weighted vote, RoGS colours) on RoGS's
      own BEV grid (0.05 m, trajectory ±7 m);
    - below it, that RoGS run's `images/final/bev_label.png` and its LiDAR road-point label render
      `road_point/bev_label.png`;
    - per-class IoU vs the LiDAR labels in `road_bev_cls_stats.json`. The script checks that both
      grids match.
  - **Frames.** The road-test world is not RoGS's AV2 world: it is anchored at the first LiDAR sweep,
    RoGS at the first `ring_rear_left` frame, 0.03–0.55 m apart on these logs. The class BEV corrects for
    this.
  - **Established metrics unchanged.** `all` and `range<=15m` (road surface vs every GT point) are
    bit-identical to before for zero-shot, MoGe, step 1000, step 9000 and AV2+nuS on the 3 logs.
  - **Likely cause of the step-1000 → 9000 IoU drop.** The LiDAR road GT includes boundary-labelled
    points (29% / 45% / 29% of points on 7fab / 02678d04 / 0b5142c1), and the established IoU scores
    road surface against all of them. Step 1000 labels more curb and sidewalk as road. With that
    mismatch removed, step 9000 is ahead on every log. Single seed, 3 logs.

    | IoU (7fab / 02678d04 / 0b5142c1) | established | surface vs GT surface | surface+boundary vs all GT |
    | --- | --- | --- | --- |
    | step 1000 | 0.608 / 0.503 / 0.689 | 0.739 / 0.579 / 0.794 | 0.756 / 0.623 / 0.676 |
    | step 9000 | 0.584 / 0.488 / 0.652 | 0.786 / 0.605 / 0.833 | 0.780 / 0.637 / 0.688 |
    | AV2+nuS 2454 | 0.578 / 0.486 / 0.670 | 0.788 / 0.619 / 0.824 | 0.779 / 0.633 / 0.672 |
    | MoGe-3 labels | – / 0.500 / 0.665 | – / 0.620 / 0.839 | – |

  - **Class IoU vs the LiDAR road-point labels on RoGS's grid.** Road / lane / crosswalk / boundary, on
    7fab:

    | 7fab | road | lane | crosswalk | boundary |
    | --- | --- | --- | --- | --- |
    | step 1000 | 0.63 | 0.00 | 0.00 | 0.52 |
    | step 9000 | 0.67 | 0.47 | 0.00 | 0.58 |
    | AV2+nuS | 0.67 | 0.32 | 0.09 | 0.57 |
    | RoGS `single_trip_av2` | 0.69 | 0.51 | 0.69 | 0.33 |

    Comparing the two:
    - RoGS is ahead on lane and crosswalk.
    - The Gaussians are ahead on boundary.
    - Road is within 0.03.

    Two caveats:
    - The Gaussians are rasterised as point centres, which leaves far-range speckle, while RoGS is
      splatted. This counts against the Gaussians.
    - RoGS is a per-scene optimisation over the whole log.
  - **More logs (2026-11-22).**
    - Runs: `vislogs_run.sh` covers the logs of the mapnn views / BEV vis samples: 0031 = 366ceb72,
      0101 = a059b6b9, 0171 = ded5ef6e. `heldout_run.sh` adds 5 logs. All use the same protocol and
      scripts (sha256 in the logs), with the same four models. `road_summary.py` builds the table.
    - The 5 added logs: 05fa5048, 47286726, 65387aee, 6c932547, e42aa296. They were drawn with a fixed
      seed from the 25 AV2 val ∩ geo-val logs that have LiDAR road GT and a RoGS run, so they are held out
      from every fine-tune, the geo run included.
    - 366ceb72 and a059b6b9 are in AV2 train; the fine-tunes trained on them, so they are not counted.
    - Held-out total: 9 logs (7fab, 02678d04, 0b5142c1, ded5ef6e and the 5 added).

    | 9 held-out logs, median | median \|dz\| | IoU established | IoU surface vs GT surface |
    |---|---|---|---|
    | zero-shot | 0.634 | 0.548 | 0.637 |
    | pilot step 1000 | 0.060 | 0.608 | 0.684 |
    | pilot step 9000 | 0.031 | 0.586 | 0.730 |
    | AV2+nuS step 2454 | 0.032 | 0.586 | 0.734 |

    - **IoU-drop explanation holds.** Step 9000 and AV2+nuS beat step 1000 on surface vs GT surface on
      9/9 logs, and lose to it on the established IoU on 8/9. Single seed per model.
    - **Crosswalk.** The fine-tunes score ≤ 0.16 class IoU vs LiDAR on every log. RoGS scores 0.33–0.69 on
      the 5 held-out logs where both the LiDAR labels and RoGS have crosswalk (7fab, 05fa5048, 65387aee,
      6c932547, e42aa296).
    - **Lane.** Step 9000 scores 0.14–0.47 and AV2+nuS 0.07–0.34, against RoGS's 0.24–0.59. Boundary is at
      or above RoGS on 7 of the 9 logs; it is below on 0b5142c1 and ded5ef6e.

**AV2 + nuScenes + Waymo on geo splits (2026-11-21, `pmt_geo_av2_nusc_waymo.yaml`).** The user chose to
train on Waymo, on the geographically disjoint splits PMT and mapnn train and evaluate on, so numbers are
comparable with theirs. Same recipe as `pmt_av2_nusc.yaml` except: geo splits; Waymo added; 695 AV2 × 5 +
554 nuScenes × 6 + 700 Waymo × 5 = 10,299 samples per epoch (about a third each), 1,288 steps / epoch on
4 GPUs × batch 2; val a fixed draw of 25 geo-val logs per dataset; `background_requires_semantics: true`.
- **Waymo masks (pending).** The current Waymo pickles have none, so a Waymo batch skips the semantic loss
  (it used to return NaN on an all-ignore target) and trains no sky cubemap. Without
  `background_requires_semantics` the background loss would treat Waymo sky as foreground (target opacity
  1) and push the model to paint the sky. Once `inference_waymo.py` has run, re-export the Waymo pickles
  (`REEXPORT_WAYMO=1 scripts/index/export_geo.sh`) and Waymo trains semantics and sky like AV2; the flag then only
  matters for frames without a mask. A run started before the re-export keeps the mask-less pickles.
- **Waymo is no longer a held-out rig.** HRDX still is. Waymo geo-test (149 segments) stays held out by
  log, and mapnn's zero-shot Waymo number is now in-domain for this model.
- **Road test logs:** 7fab is AV2 geo-val; 02678d04 and 0b5142c1 are geo-train, so on this model the
  road test scores two training logs.
- Verified: unit tests (`tests/test_pmt_mixed_labels.py`), all 2,349 index pickles load, and one item per
  dataset through the full config on CPU (context 56 / 48 / 40 images; depth valid 95% / 89% / 75%).
  Smoke (`pmt_geo_waymo_smoke.yaml`, one Waymo geo-train segment, batch 1, GPU 2 shared with the
  AV2 + nuScenes run): 2 steps + val, every loss finite, `last.ckpt` written, val PSNR 15.70; skipped as
  designed: background, primitive_semantics, primitive_velocity. `primitive_distance` is 11.2 / 10.4 m at
  steps 0 / 1 (AV2 + nuScenes smoke: total loss 6.7–8.0), in line with the released model's zero-shot
  Waymo range ratio of 0.47 (§3). Peak memory and s/step not measured (GPU shared). The full 3-dataset
  config on 4 GPUs has not been run.
- **5-class head (decided 2026-11-22).** The 8-class runs barely predict CROSSWALK (class IoU vs LiDAR
  0.00–0.09 on 7fab, against RoGS's 0.69), so this run keeps the released 5-class head (OTHERS, EGO, SKY,
  ROAD, MOVABLE) unchanged, with no widening. The index pickles stay 8-class; `semantic_remap:
  {5: 3, 6: 3, 7: 0}` folds LANE and CROSSWALK into ROAD (paint is road surface) and BOUNDARY (curb,
  sidewalk, median, traffic island, …) into OTHERS. ROAD_SEMANTIC flags are unchanged by this, because
  BOUNDARY was never road surface. Map classes are to be assigned after the fact, either by projecting the
  Gaussians into the M2F masks and voting, or by RoGS optimisation. Neither is built yet. The road test on
  this model saves ROAD only (`inurec_road_run.py` keeps BOUNDARY for 8 classes only), so compare it on the
  road-surface metrics.
  - Verified on CPU: on 2 AV2 and 2 nuScenes geo-val items, the remapped labels contain only classes 0–4.
    They equal the 8-class labels with the fold applied, pixel for pixel (ROAD share = old ROAD + LANE +
    CROSSWALK share).
  - Smoke (`pmt_av2_nusc_smoke.yaml` with the 5-class head and remap, batch 1, GPU 1 shared): released
    head loaded with 0 unexpected keys. 4 steps + val, every loss finite (total 6.7–8.0, the 8-class smoke's
    range), `primitive_semantics` 0.17–0.27. Checkpoints at steps 2 and 4 and `last.ckpt` written; val
    PSNR 14.48. Only `primitive_velocity` skipped. Smoke only, no eval.
  - Comparison: against `pmt-av2-nusc-2ep` this run changes the data and splits as well as the head, so
    the head's effect cannot be read from it alone.
- **Licence.** Waymo Open Dataset terms now apply to these checkpoints; they are not yet recorded in
  mapnn `docs/data-provenance.md` ("Other datasets").

**Risks.**
- **Compute.** The single-dataset pilot took ~30 h on one shared GPU, and the box's GPUs are
  mostly occupied.
- **Label quality varies by dataset.** Use DVGT's filtered lists.
- **The semantic head sees only AV2 and nuScenes.** It may drift on other rigs, Waymo included.

**Open decisions.**
- Held-out rigs: decided 2026-11-21 for `pmt_geo_av2_nusc_waymo.yaml`: Waymo in training (geo split),
  HRDX held out.
- Keep the 8-class semantic head: decided 2026-11-22. Train the released 5-class head, and assign map
  classes after the fact.
- Initialise from step 9000 or from the released weights.
- GPU budget.

## 4. Cross-window supervision on OpenScene (overfit10 A/B, 2026-11-29 – 12-01)

**Question.** Does supervising a chunk with frames from *outside* its context window
(`PMTIndexDatasetConfig.outside_supervision`, default off) make it render better away from that window?

**Arms.** The two runs differ only in `outside_supervision` (checked: the `resolved.yaml` files differ in
`run_id` and that field alone).

| | A: frozen-4 | B: frozen-4 + outside |
| --- | --- | --- |
| Config | `pmt_openscene_overfit10_sweeps_frozen4.yaml` | `pmt_openscene_overfit10_sweeps_frozen4_outside.yaml` |
| Run | `pmt-openscene-overfit10-sweeps-frozen-4ep` (started 2026-11-29) | `pmt-openscene-overfit10-sweeps-frozen-outside-4ep` (started 2026-11-30) |
| Outside supervision | off | 2 sweep frames per camera, 0.25–2.5 s before or after the context window; RGB / LPIPS on the static layer + sky, on the pixels the context observed |

Shared: 10 OpenScene geo-train runs, stem + ViT blocks 0–3 frozen, seed 38, 4 GPUs × batch 2, lr 5.7e-5,
1000 steps (4 epochs × 250), all completed; checkpoints at steps 500 and 1000 and `last.ckpt`. Code: HEAD
`435b2c9` plus the **uncommitted** cross-window and encoder-tuning changes (`training/cross_window.py`,
`model/encoder_tuning.py` and edits to the dataset, schema, model, renderer and system).

**Training-log `val/psnr`** (context-frame renders, 307 geo-val runs, 50 batches): no difference.

| step | 249 | 499 | 749 | 999 |
| --- | --- | --- | --- | --- |
| A | 18.91 | 19.09 | 19.04 | **19.06** |
| B | 19.29 | 18.93 | 18.96 | **19.01** |

B's `train/outside_psnr` rose from 16.49 (steps 9–249) to 17.54 (steps 759–999). A does not log it.

**E2: render quality outside a chunk's own window.** The script is `tools/e2_extrap.py` (`python tools/e2_extrap.py
<out_dir> <log.pkl> <ckpt|released>`, moved from `outputs/e2/` on 2026-12-01 with no change to its contents). Launchers and results: `outputs/e2/` (`run_one_capped.sh`, `after_frozen_outside.sh`;
gitignored). Each run used GPUs 0–3, capped at 25% memory per process.
- Data: 22 OpenScene 2 Hz index logs. 10 are the overfit10 train runs (`logs_train.txt`); 12 are geo-val
  runs (`logs_val.txt`), not trained on.
- Chunks: the shipped predict chunking (`--n-frames 8`, 750 ms max gap, whole log).
- Targets: keyframes that are not context frames, binned by time relative to the chunk's context span.
  One target per (chunk, camera, bin, side).
- Render: the chunk's merged static layer + observed sky, no dynamic layer.
- Pixels: covered (the MoGe-3 label point is seen by a context frame of the chunk, within 5% + 0.5 m) and
  static (not MOVABLE / EGO / SKY). The mask comes from labels only, so it is the same for both arms.
- Scored with `last.ckpt` (step 1000) of each run, A on 2026-11-30 and B on 2026-12-01. Both arms score the
  same 19,761 targets, paired by (log, chunk, camera, time).

Mean PSNR on the mask, B − A. "Logs" = logs where B's mean is higher / logs with targets in that bin.

| bin | train n | A | B | Δ | logs | val n | A | B | Δ | logs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| inside window | 1110 | 19.71 | 19.94 | +0.23 | 10/10 | 1032 | 20.97 | 21.28 | +0.30 | 12/12 |
| behind 0–0.5 s | 528 | 19.11 | 19.45 | +0.33 | 10/10 | 456 | 20.44 | 20.86 | +0.42 | 11/11 |
| behind 0.5–1 s | 976 | 18.90 | 19.21 | +0.31 | 10/10 | 888 | 20.46 | 20.83 | +0.36 | 12/12 |
| behind 1–2 s | 1032 | 18.35 | 18.65 | +0.30 | 10/10 | 936 | 20.02 | 20.36 | +0.34 | 12/12 |
| behind 2–3 s | 1032 | 17.58 | 17.88 | +0.30 | 10/10 | 936 | 19.50 | 19.86 | +0.36 | 12/12 |
| behind 3–5 s | 1031 | 16.91 | 17.15 | +0.24 | 10/10 | 935 | 19.06 | 19.43 | +0.37 | 12/12 |
| ahead 0–0.5 s | 520 | 18.85 | 19.27 | +0.42 | 10/10 | 496 | 20.26 | 20.73 | +0.47 | 12/12 |
| ahead 0.5–1 s | 1032 | 18.64 | 19.07 | +0.43 | 10/10 | 927 | 20.23 | 20.69 | +0.45 | 12/12 |
| ahead 1–2 s | 1032 | 17.69 | 18.12 | +0.43 | 10/10 | 936 | 19.64 | 20.06 | +0.42 | 12/12 |
| ahead 2–3 s | 1031 | 17.04 | 17.46 | +0.41 | 10/10 | 936 | 19.22 | 19.66 | +0.44 | 12/12 |
| ahead 3–5 s | 1025 | 16.40 | 16.77 | +0.37 | 10/10 | 934 | 18.85 | 19.25 | +0.40 | 12/12 |
| **all outside** | 9239 | 17.83 | 18.18 | **+0.35** | 10/10 | 8380 | 19.70 | 20.10 | **+0.40** | 12/12 |

Per-log gain over all outside bins: +0.19 to +0.56 dB (train), +0.22 to +0.68 dB (val). The median rendered
depth error `|d_render / d_label − 1|` matches between the arms to within 0.004 in every bin.

**Reading.**
- Outside supervision improves E2 PSNR by about +0.35 dB (train logs) and +0.40 dB (val logs), on every
  log and in every bin. Depth is unchanged, so the gain is in appearance, not geometry.
- It is mostly not specific to extrapolation. Targets inside the window gain +0.23 / +0.30 dB as well; the
  outside bins gain about 0.1 dB more. Frames ahead of the window gain more than frames behind it.
- `val/psnr` shows no gain. It scores the context frames themselves with the full render; E2 scores
  non-context keyframes, static layer only, on covered static pixels. Whether that difference accounts
  for the whole disagreement is not checked.

**Caveats.** Single seed. Overfit setting: 1000 steps on 10 train runs. Only 12 held-out logs. The training
code (cross-window, encoder tuning) is not committed. These numbers do not carry over to a full-data run.

### Full-data run: LoRA + outside supervision (2026-12-01 – 12-02)

**Run.** `pmt_openscene_motion_sweeps_lora_lr10_outside.yaml`, run `pmt-openscene-motion-sweeps-lora-lr10-outside`:
443 OpenScene geo-train runs (sweeps index), stem + ViT blocks 0–3 frozen, LoRA rank 16 / alpha 16 on blocks 4–11
at 10× lr, outside supervision as in arm B2. Seed 38, 4 GPUs × batch 2, lr 5.7e-5, 4 epochs = 2216 steps, all run;
final weights `checkpoints/epoch=epoch=04-step=step=2216.ckpt` (= `last.ckpt`). 34.4 s/step, 21.2 h on GPUs 0–3.
Same code state as the overfit10 runs (HEAD `435b2c9` + the uncommitted cross-window / encoder-tuning code).

**Baseline.** `pmt-openscene-motion-4ep` (`pmt_openscene_motion.yaml`): full fine-tune on the 2 Hz index, no
outside supervision; same seed, steps, batch, lr and val. **Confounded**: this run changes three things against it
(sweeps train index, frozen-4 + LoRA, outside supervision). The single-variable baseline,
`pmt_openscene_motion_sweeps_lora_lr10.yaml` (outside supervision off), has not been run.

**Training-log `val/psnr`** (context-frame renders, 307 geo-val runs, 50 batches):

| step | 553 | 1107 | 1661 | 2215 |
| --- | --- | --- | --- | --- |
| motion-4ep | 18.95 | 19.84 | 20.30 | **20.41** |
| lora-lr10-outside | 19.11 | 20.14 | 20.04 | **20.20** |

Train metrics over the last epoch are also behind (PSNR 20.85 vs 21.28, `primitive_distance` 1.77 vs 1.54, LPIPS
0.285 vs 0.256): the LoRA run underfits rather than overfits. In overfit10, LoRA rank 16 (lr_scale 1) left the
depth loss at 1.85 against 1.31 for the arms without LoRA, so the rank is the suspected limit; rank 64 is being
tested on overfit10 (`pmt_openscene_overfit10_sweeps_lora_r64.yaml`, launched 2026-12-02).

**E2** (`tools/e2_extrap.py`, same 22 logs and protocol as above). The step-2216 checkpoint was scored on
2026-12-02 (`outputs/e2/full-lora-lr10-outside-2216/`); motion-4ep's `last.ckpt` on 2026-11-29
(`outputs/e2/4ep-motion/`). Same 19,761 targets, paired. The last column is the overfit10 full fine-tune
(`outputs/e2/full-4ep/`, sweeps index, no LoRA, no outside supervision) for reference.

| bin | train n | motion-4ep | lora-out | Δ | logs | val n | motion-4ep | lora-out | Δ | logs | overfit10 full (val) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| inside window | 1110 | 19.06 | 19.97 | +0.91 | 10/10 | 1032 | 20.09 | 21.81 | +1.72 | 12/12 | 21.01 |
| behind 0–0.5 s | 528 | 18.65 | 19.51 | +0.86 | 10/10 | 456 | 19.56 | 21.38 | +1.82 | 11/11 | 20.49 |
| behind 0.5–1 s | 976 | 18.47 | 19.33 | +0.86 | 10/10 | 888 | 19.52 | 21.32 | +1.81 | 12/12 | 20.55 |
| behind 1–2 s | 1032 | 17.90 | 18.76 | +0.86 | 10/10 | 936 | 19.04 | 20.81 | +1.77 | 12/12 | 20.09 |
| behind 2–3 s | 1032 | 17.07 | 17.98 | +0.91 | 10/10 | 936 | 18.50 | 20.28 | +1.78 | 12/12 | 19.62 |
| behind 3–5 s | 1031 | 16.30 | 17.28 | +0.99 | 10/10 | 935 | 18.00 | 19.78 | +1.78 | 12/12 | 19.22 |
| ahead 0–0.5 s | 520 | 18.54 | 19.27 | +0.73 | 10/10 | 496 | 19.48 | 21.23 | +1.75 | 12/12 | 20.33 |
| ahead 0.5–1 s | 1032 | 18.42 | 19.19 | +0.76 | 10/10 | 927 | 19.54 | 21.17 | +1.63 | 12/12 | 20.32 |
| ahead 1–2 s | 1032 | 17.61 | 18.27 | +0.66 | 10/10 | 936 | 18.91 | 20.49 | +1.58 | 12/12 | 19.75 |
| ahead 2–3 s | 1031 | 16.93 | 17.60 | +0.68 | 10/10 | 936 | 18.54 | 20.04 | +1.50 | 12/12 | 19.34 |
| ahead 3–5 s | 1025 | 16.26 | 16.99 | +0.72 | 10/10 | 934 | 18.13 | 19.60 | +1.46 | 12/12 | 18.91 |
| **all outside** | 9239 | 17.50 | 18.31 | **+0.80** | 10/10 | 8380 | 18.85 | 20.53 | **+1.68** | 12/12 | 19.80 |

Per-log gain over all outside bins: +0.35 to +1.82 dB (train logs), +0.75 to +3.15 dB (val logs). Median depth
error over all outside bins: 0.063 vs 0.066 (train logs), 0.065 vs 0.065 (val logs).

**Reading.**
- On E2 the LoRA + outside run beats motion-4ep on every log and bin, by +1.68 dB on the held-out val logs;
  `val/psnr` goes the other way (−0.21). The two metrics disagree, as in overfit10.
- Most of the E2 gain is probably the sweeps train index, not LoRA or outside supervision: the overfit10 full
  fine-tune (sweeps, neither LoRA nor outside, 10 runs) already beats motion-4ep by +0.95 dB on val logs outside
  the window. The overfit10 A/B puts outside supervision at about +0.4 dB in that setting. Neither is isolated at
  full scale.
- For the rendering-engine use (rendering a traffic-sim ego's camera views away from the logged ones), E2 is
  the metric that matters, not `val/psnr`.

**Caveats.** Single seed. Confounded against its baseline (three changes). The 10 E2 train logs are also in
motion-4ep's training set; only the 12 val logs are held out. E2 scores the static layer only, on covered
static pixels.

## 5. Opacity ramp: proximity render and presence-selection split (2026-12-13 – 12-14)

**Problem.** In a merged export, a static surface often takes its colour from a chunk's last frames, so the
background warps when the view moves. Three-agent consensus (`outputs/merge_diag/opacity_ramp/CONSENSUS.md`): density is
trained only through the composite of all views' copies, and the head learns to make a copy transparent when another
view saw its surface from closer (it reads this from the pose tokens). On a forward drive that other view is a later
frame. Two fixes were proposed: an inference-only render (`--proximity-render`) and a head change trained as a
fine-tune (`presence_split` + `render_local`).

### `--proximity-render` (validated)

- **What it does.** Default off; requires `--merge`. The CLI also runs "own-last" passes: for each context view,
  the copies come from the pass whose context ends at that view (17 extra prefix passes per chunk). Each frame is
  composited in bands by the distance from the copy's source camera to the render camera: nearest + 1.5 m, then
  ≤ 5 m, then ≤ 20 m. Where the owner chunk's single-pass opacity is ≤ 0.5, the single-pass render is kept. Writes
  `<seq>.proximity.mp4`, `proximity_images/` (with `--save-video-frames`) and the viewer sidecar `<seq>.proximity.pt`.
  Static layer and sky only; dynamic layers are not drawn.
- **Validation** (`outputs/merge_diag/proximity_val/`, criteria in `PREREG.md` written before any result, numbers
  in `RESULTS.md`). Fine-tune `pmt-openscene-full-sweeps-pamv-front3-lora-r128-outside-reproj-8ep` step 2000;
  5 OpenScene geo-val logs; CAM_F0 / L0 / R0, T = 18. Median paired per-frame PSNR difference on held-out frames
  (colour-fitted, static layer + sky):

  | criterion | rule | result [frames] |
  | --- | --- | --- |
  | C1 proximity − single pass, moving, frames 3–8 of a chunk | ≥ +0.8 dB | **+1.34** [156] |
  | C2 proximity − merged export, moving, all positions | ≥ +1.5 dB | **+2.14** [455] |
  | C3 proximity − single pass, stopped | ≥ −0.3 dB | **−0.12** [150] |
  | C4 released `.pth`, default flags, before vs after the change | unchanged | same Gaussian count, positions ≤ 3e-5 m, video mean \|d\| 0.000 u8 |

  Per log, C1 ranges from +0.64 (00451, mostly slow chunks) to +2.06 dB, and C3 is −0.31 dB on 01416. The gain
  grows with chunk travel.
- **Caveats.** Single seed, one checkpoint, 5 logs. Not measured: released weights, other rigs, off-trajectory
  views. The own-last copies come from 1–17-frame passes, which are out of distribution: the opacity_ramp harness
  measured +1 to +26 % depth error at 20–60 m. The render picks copies per viewpoint, so the PLY itself does not
  improve.
- **Viewer.** `tools/viewer.py` shows an "rgb (proximity)" render mode when `<seq>.proximity.pt` sits next to the
  PLY. The sidecar is 2.9 GB on 02778 (6 chunks; base and own-last copies, fp32 positions). The viewer loads it at
  start and holds it as float32 in host RAM: about 4 GB or more, even if the mode is never used. It stores each chunk's
  copies in the PLY's frame. The owner chunk is the one whose context span holds the time slider. The CLI and the
  viewer share one compositing method (`ProximityRenderer.compose`). After the refactor, CLI frames are identical to
  those from before it (496 frames, mean |d| 0.000 u8). At 3 CAM_F0 context cameras of 02778, the viewer's
  proximity render matches the CLI's PNGs at 42.9–48.7 dB (reference: viewer "rgb" vs CLI render, 50.3–50.4 dB).
  Off-trajectory views are not validated.

### `presence_split` + `render_local` (implemented, smoke only, not trained)

- **What it changes.** `model.decoder.presence_split` (default off) adds a 9th row to the Gaussian head: a
  selection logit `s`, zero-initialised. With `a` the released opacity logit:
  - the composite opacity is `sigmoid(a.detach() + s + shift)`;
  - the presence is `sigmoid(a + shift)`.

  At step 0 both equal the source model's opacity exactly. `loss.render_local` (default 0) trains the presence.
  For up to `render_local_frames` (8) of the window's own supervision frames (never outside frames), it renders the
  copies whose source camera is within nearest + `render_local_band_m` (1.5 m) of the frame. Every field except
  presence is detached. Pixels are gated to where the composite is opaque (> 0.5) or sky. A frame left with no
  scored rgb pixel is skipped, and the term is skipped when no frame is left. A config with `render_local > 0` and
  no split raises at validation.
  - **The split holds at the head only.** At the head, `render_local` reaches only `a` and the composite only `s`.
    The two rows share the head's trunk and the encoder, and `a` sits inside the composite logit, so `render_local`
    also moves the composite. Measured: the 24-step runs with `render_local` 1.0 and 0 are identical at step 0 and
    differ at step 1 (composite rgb loss 0.0080199 vs 0.0080165).
  - Initialising from a checkpoint with an 8-row head (`init_full_keep_heads`) appends the zero row.
  - `run_inference.py --checkpoint` detects a 9-row head.
  - With presence available, `--proximity-render` uses the presence copies in place of the own-last passes: one
    pass per chunk, no prefix passes. The copies come from the layer before the export prune and are pruned by
    presence, since the export prune drops copies by the composite opacity, which are the ones presence keeps.
- **Verified.**
  - Unit tests (`tests/test_presence_split.py`, `tests/test_local_render.py`).
  - The released `.pth` still loads with `strict=True` with presence None.
  - A 9-row checkpoint loads strict; at step 0 its presence equals its densities on 7.2 M static Gaussians.
  - Smoke from the step-2000 fine-tune (`pmt_openscene_presence_split_smoke{,_resume}.yaml`, one GPU, memory
    fraction 0.4), re-run after the review fixes: 1 step, `last.ckpt`, resume 1 step from that run's step-1
    checkpoint; all 23 train terms finite; `render_local` 1.34 and 1.62 (outside supervision on). The re-run's resume
    used `outputs/merge_diag/presence_split/smoke_fix_resume.yaml`, which is the `_resume` config pointed at the
    re-run's step-1 checkpoint. The repo's `_resume` config resumes the run named `pmt-openscene-presence-split-smoke`.
  - Timing not resolved. 24 steps at batch 1, 18 frames, on a shared GPU took 6:17 with `render_local` 1.0 and 6:24
    with 0. These are total wall times, including validation and warm-up, with 2 loader workers on a shared host. The
    run without the loss was the slower one, and the limiter was not identified.
  - CLI `--proximity-render` on a presence-split checkpoint (02778): exit 0, 0 own-last passes.
  - CLI `--proximity-render` on the step-2000 fine-tune with the selection bias set to −3, so composite ≠ presence
    (`outputs/merge_diag/presence_split/e2e_presence_s_minus3.log`): exit 0, 0 own-last passes. On each of the 6
    chunks, presence keeps 5.0–5.6 M of 7.0–7.5 M copies, where the composite prune would keep 3.9–4.5 M.
  - Released `.pth`, default flags, after the fixes: same Gaussian count, positions ≤ 3.1e-5 m, dynamic and cameras
    exact, video mean |d| 0.000 u8 (`proximity_val/compare_contract_after3.txt`).
- **Not done.** No training run, so no quality result. Prepared and **not launched** (the GPU budget is the user's
  call): `pmt_openscene_presence_split_arm.yaml` (`render_local` 1.0) and `..._control.yaml` (0). They differ only
  in `render_local` and `run_name`. Each is 500 steps from the step-2000 fine-tune on the recipe's data, 4 GPUs ×
  batch 2. Per-GPU memory at batch 2 with the loss on, measured 2026-12-14 on one GPU (`probe_b2_arm.yaml`, 8 steps):
  peak 84.0 GiB allocated, 85.7 GiB in nvidia-smi; DDP adds its buckets for 120 M trainable params. It does not fit
  next to the jobs sharing GPUs 1–3 that day (78–88 GB free). 141 s/step on a shared GPU.
- **Proposed validation.** Re-run the `proximity_val` harness (same 5 logs, `PREREG.md` criteria). Compare arm vs
  control with presence copies in place of the own-last passes: C1–C3 relative to own-last, and the own-last depth
  error. Because `render_local` also moves the composite (above), composite non-regression is a gate. The proposed
  rule is arm `val/psnr` and E2 not worse than the control by more than 0.1 dB; the user fixes the threshold before
  launch. The arm's `val/loss` includes `render_local`, so compare `val/psnr`, not `val/loss`; checkpoint selection
  already monitors `val/psnr`.
- **Architect review (2026-12-14).** It found two bugs that every check above missed: each check used a checkpoint
  with `s ≈ 0`, where composite and presence are the same number.
  - The presence copies were pruned by the composite opacity. Now they are pruned by presence. Covered by a unit
    test with `s ≠ 0`, and by the CLI on a checkpoint with `s = −3` (below).
  - `render_local` could be NaN on an outside frame with no kept pixel. Now it uses inside frames only and skips
    empty frames, with a unit test of the skip.

  The training step has no finite-loss guard of its own.

## 6. OpenScene depth labels re-fitted to accumulated LiDAR, unsupported or conflicting pixels masked (2026-12-17)

**Problem.** The OpenScene MoGe-3 labels are a per-image affine of MoGe-3 fitted to the frame's own LiDAR. They read
short beyond 40 m and disagree across cameras and frames, which shows up as merge ghosting. Measurements are in the
gitignored `outputs/merge_diag/label_consistency/RESULTS.md` (11 train runs, CAM_F0 / L0 / R0).

**Built** (`tools/index_export/field_depth.py`, `scripts/index/export_openscene_field.sh`; the method, its evaluation
and the threshold are in the tool's docstring):
- Each keyframe label is re-fitted to the LiDAR of keyframes i ± 6 (± 3 s). Movers are removed by their track boxes,
  and the own sweep is added unfiltered, so objects present now still occlude. MOVABLE pixels use the own sweep alone.
- The fit is a per-image log-quadratic curve plus a smoothed residual field.
- Pixels where the LiDAR support (blend) is below 0.9 are written as 0 (unknown), and so are sky pixels and values
  outside [1, 150] m. Every depth loss already ignores 0, as the Instant NuRec recipe does for pixels its accumulated
  LiDAR misses.
- v3 (2026-12-18, user direction: judge a label against the measurement, not against the other estimate) adds two
  masks, both written as 0:
  - **Conflict with the LiDAR** above 0.15 (`--max-conflict`). Per pixel it is the mean |log(z_j / F_j)| of the fit
    returns averaged into it, with the fit's own kernel; F_j is the field at the return's own pixel. It catches
    mixed-depth regions: see-over at near objects, glass, foliage and part of the halos. 0.15 is about 10× the
    near-range median.
  - **A per-image quality filter** (`--quality-filter`): images flagged `use_lidar_proj_depth` are written all 0.
    The frames stay in the index, so sampling is unchanged. v3 used DVGT's flags under its `openscene_moge3`
    thresholds (11.7 % of images). v4 (2026-12-18, user choice) keeps a subset of them: raw MoGe-3 vs own LiDAR abs
    rel ≤ 0.2448 and δ ≥ 0.6986, `roe_align` scale in [0.812, 1.2319], LiDAR count ≥ 3184. It drops DVGT's shift,
    valid-ratio and uv-std criteria: on 1,809 sampled images the field labels' conflict with the LiDAR does not rise
    with them, and the frames they alone reject look like passing ones. `tools/index_export/quality_filter.py`
    writes the flags from DVGT's per-image scores (`--dvgt` reproduces DVGT's own flags, 0 of 1,084,408 differ) to
    `data/moge3/meta/moge_pred_filter_parquet/openscene_lvpgh_field.parquet`; provenance in
    `tools/moge_labels/README.md`, and each pickle records the thresholds (`depth_labels.quality_filter_meta`).
- The one consumer that reads 0 differently is the outside-supervision observed-space check
  (`cross_window.py::observed_space_mask`): it counts a 0 pixel as seen, as it does sky.

**Why mask.** Where LiDAR reaches, the re-fit wins against a held-out sweep: the bias at 80–150 m drops from −19 % to
−5 %. Where it does not, the re-fit is no better than the original and less consistent. Those are the tops of far
buildings and trees above the LiDAR's top beam: 22 % of label pixels at 80–150 m have support below 0.1. Pixels with
support of 0.9 or more are more consistent than the original on every median. The 0.5–0.9 band is not: at 80–150 m it
is twice as inconsistent for the same camera, with heavy tails.

**Defect found and fixed before release.** The first full export fitted static pixels to the accumulated LiDAR alone.
It saw through objects present now that the segmentation does not call MOVABLE, such as an LED billboard truck
labelled OTHERS, because their track boxes remove them from the accumulated sweeps. The check (41 runs) holds out half
of each image's own sweep. It counts kept static-class labels under 10 m that lie beyond 1.5× a held-out return:

| labels | share beyond 1.5× |
|---|---|
| original | 0.84 % |
| first export | 2.83 % |
| with the own sweep added unfiltered | 0.78 % |

With the own sweep added, the share is lowest in every range bin. Caveat: in the fixed variant the held-out half is
interleaved with points used in the fit, so part of that improvement is by construction. The labels were re-exported
with the fix.

**Data.**
- Trees:
  - `data/index/geo/openscene_sweeps_field/train` (443 runs);
  - `.../openscene_sweeps_field_T18/train` (the 407 runs of `openscene_sweeps_T18`, as symlinks);
  - labels under `data/moge3/field_depth/openscene/`.
- Coverage: 284,850 front3 keyframe images, 0 errors, 0 unfit.
- Only CAM_F0 / L0 / R0 carry depth there. The other cameras have `depth = None`, so a config on this index must stay
  on the front 3.
- Each pickle records a `depth_labels` provenance dict. The labels derive from the MoGe-3 labels and OpenScene LiDAR,
  so they carry both sets of terms.

Masked share of label pixels on the 407 runs (v4), by stage in the order applied, binned by the original label's
depth:

| stage | all | 1–10 m | 10–20 | 20–40 | 40–80 | 80–150 |
|---|---|---|---|---|---|---|
| support < 0.9, z outside [1, 150] m | 4.9 % | 1.3 % | 1.6 % | 4.3 % | 10.4 % | 48.6 % |
| then conflict > 0.15 | 7.5 % | 4.3 % | 5.1 % | 9.3 % | 18.5 % | 17.5 % |
| then image quality filter | 7.7 % | 9.0 % | 7.1 % | 7.5 % | 6.5 % | 2.3 % |
| **total** | **20.1 %** | 14.6 % | 13.9 % | 21.1 % | 35.4 % | 68.5 % |

The filter fails 9.3 % of the images (26,448 of 283,548; v3 with DVGT's flags: 33,309, 11.7 %, total 21.8 %). Per
run, the kept share has a median of 78.5 % and a minimum of 32.6 %; 5 of 407 runs keep less than half. The support and
conflict stages are identical to v3 on every run, and no image fails that passed v3.

**Checks.**
- Codec round trip: zeros preserved, max |log ratio| 3.9e-5.
- Decoded label counts equal the exporter's counts.
- No pixel gains a label the original lacked, and every non-depth index field is unchanged.
- The linted exporter reproduces the shipped PNGs byte for byte (one run, 33 files).
- `PMTIndexDataset` with the field config on the real T18 tree: 2035 samples, context (54, 280, 504, 1), finite. On 3
  runs × 2 samples, rgb, flags and semantics are identical to the original index, and only the depth differs
  (re-checked on v3 and v4).
- v3 and v4: on 12 keyframes, a recomputation with the exporter's functions equals the exported PNG
  (`final_figs.py`, below).

**Known artifacts (visual check, 8 keyframes).** The figures are in the gitignored
`outputs/merge_diag/label_consistency/vis_field/`. The labels inherit three LiDAR artifacts, which a held-out-LiDAR
score cannot see:
- **See-over at near objects:** a parked pickup's edge goes from 3.0 to 6.6 m.
- **Foreground halos:** the background beside poles and trunks is pulled nearer, 24.5 to 9.0 m.
- **Through glass and foliage gaps:** windows and canopy are pushed farther, about 1.6–2×.

On 41 runs, field and original disagree by more than 1.5× on 2.0–5.2 % of kept pixels in each range bin under 40 m.
There MoGe-3 is accurate, so these are most likely artifacts. Beyond 40 m the large changes include genuine
corrections.

**After the v3 / v4 masks (12 keyframes, 2026-12-18).** The figures are in the gitignored
`outputs/merge_diag/label_consistency/final_figs/` (v3) and `final_figs_v4/` (`index.html`): 8 earlier keyframes and
4 random ones, each masked pixel coloured by its reason.
- Removed: the billboard frame, whole, by the scale criterion (v3 and v4); the pickup's see-over band; foliage; most
  of the stop-sign and bike-rack halos; far facades where MoGe-3 and the LiDAR disagree.
- Still kept with a wrong field:
  - pole and trunk halos where only the pole's returns reach: the wall beside the pole is pulled nearer by up to 0.4
    in log. Conflict cannot see LiDAR that is wrong in the same way throughout;
  - vehicle edges, which bleed both ways (MOVABLE pixels fit the own sweep alone);
  - the OTHERS-labelled part of a fixed ego-vehicle blob at the bottom of L0 / R0, ~0.1–0.2 % of the image, which
    takes the road depth behind it.
- DVGT's filter (v3) also dropped frames whose labels look fine: 02778 F0 failed valid ratio by 0.4 point with abs
  rel 0.103, and 00149 L0 failed uv std by 0.7. v4 keeps both (90.1 % and 90.2 % of their label pixels); the other
  10 keyframes are unchanged.

No fix for the remaining halos and edges is built.

**Not done.** No training. `pmt_openscene_full_sweeps_pamv_front3_lora_r128_outside_reproj_field.yaml` is the
reproj full-data run with one change, the train index. Val stays on the original labels. It is prepared and **not
launched**: the GPU budget is the user's call. Judge it against the reproj run at the same step on E2, the merge
diagnostic and label-free geometry, not on val depth losses.
`pmt_openscene_full_sweeps_pqmv_front3_lora_r128_outside_reproj_field.yaml` makes the same one change to the
pq-multiview run (`...-pqmv-front3-lora-r128-outside-reproj-8ep`); also not launched. Smoke (2026-12-20, one GPU, log
00885 from the field tree): a T = 4 scratch variant of `pmt_openscene_pqmv_lora_r128_reproj_field_smoke.yaml`, since
the GPUs were shared with evaluations. 3 steps + resume for 3: exit 0, saves and resumes, all 22 train columns finite,
with 2 all-0 images in one of the 3 samples. Smoke only, no eval. The full-size (T = 18) smoke was not run.
`pmt_openscene_full_sweeps_pqfront_lora_r128_outside_reproj_field.yaml` (2026-12-20) makes it to the pq-front run
(`...-pqfront-lora-r128-outside-reproj-8ep`). It validates and loads (2035 samples; on 4 of them rgb and flags equal
the original index and 5.4–10.8 % of label pixels are masked). The user trained it (run
`pmt-openscene-full-sweeps-pqfront-lora-r128-outside-reproj-field-8ep`, 4 GPUs, 2026-12-20 18:19 to 12-21 07:16,
2000 steps, step 2000 saved; val/psnr 22.13 vs 22.21, val on the original labels). Evaluated 2026-12-21 at step 2000
against the reproj run's step 2000 with its 2026-12-17 protocols and outputs (`outputs/merge_diag/run_pqfront_field.sh`;
no inference code changed in between; repo at `ae26cb8` plus uncommitted changes):
- E2 (22 logs, CAM_F0, T = 18; `outputs/e2/cmp_` / `perlog_pqfront-full-reproj-2000_T18__pqfront-full-reproj-field-2000_T18.json`):
  level. Val outside 23.05 → 23.10 dB (+0.05, 95 % CI over logs [−0.12, +0.21], 5/12 logs up), val inside +0.18
  [−0.05, +0.40] (7/12); train outside −0.06 [−0.27, +0.12] (3/10), train inside +0.11 [−0.13, +0.38] (6/10). E2 depth
  \|rel\| is scored against the original MoGe labels, so it cannot credit the new ones: val level (0.045 → 0.046),
  train +0.015 (0/10 logs lower), the fine-tune moved away from the labels it no longer trains on.
- Merge diagnostic (logs 00885 / 01008 train, 02778 val; `outputs/merge_diag/pqfront-full-reproj-field-2000_T18`):
  merged scene (m5vox, raw) 19.85 → 20.09 / 17.46 → 18.18 / 19.11 → 20.26 dB (+0.23 / +0.72 / +1.14, frame-bootstrap
  CIs exclude 0); single pass +0.24 / +0.40 / +0.75; merge gap (single − m5vox) 0.97 → 0.97 / 1.21 → 0.89 /
  1.86 → 1.47. The reproj fine-tune had widened the gap over released pq-front (0.71 / 1.09 / 1.58); on 01008 and
  02778 the field run brings it below the released gap, on 00885 not. Three logs, single seed.
- Merged exports with CAM_F0 videos (10 overfit10 logs, box-track motion, 20M Gaussians):
  `outputs/predict/openscene-full-pqfront-reproj-field-2000`. Side by side with the original-label export
  (`outputs/merge_diag/field_vs_orig_videos/index.html`, `field_vs_orig_videos.py`: camera | original | field, 10 Hz):
  PSNR vs the camera image +0.11 to +1.25 dB on all 10 logs (field ahead on 59–100 % of frames; all pixels, train
  logs). Far landmarks the original model smears (a tower, billboards) render whole; sky-coloured halos around far
  objects and streaky texture at the image edges remain (the streaks in both).
- Depth vs LiDAR (2026-12-21; `tools/e2_extrap.py` with the new default-off `E2_LIDAR=1`, E2's own numbers reproduce
  to 1e-5 dB; `outputs/e2/run_lidar_pqfront.sh`, pooled by `outputs/e2/cmp_lidar.py` into
  `outputs/e2/cmplidar_pqfront-full-reproj-2000_T18-lidar__pqfront-full-reproj-field-2000_T18-lidar.json`): E2's
  rendered depth vs each target keyframe's own LiDAR sweep (static points, see-through dropped), same rows and pixels
  for all arms. Val logs (never in the field fit), median |rel|, original → field: inside 0.044 → 0.051 (+0.007, CI
  over logs [+0.002, +0.013], 3/12 logs lower); by range 0–10 m 0.028 → 0.033, 10–20 m 0.037 → 0.047, 20–40 m
  0.059 → 0.070, 40–80 m level, 80+ m 0.25 → 0.21 (CI spans 0). Outside +0.005 [−0.000, +0.013]. The field model
  renders shorter: bias at 20–40 m −2.7 % → −5.3 % (inside), −1.9 % → −5.7 % (outside). Train logs: level inside
  overall, better beyond 40 m (80+ m 0.175 → 0.082, 9/10 logs), worse at 10–40 m outside. Released pq-front reads
  0.30–0.34 (its ×0.57 scale error). The original label on the same pixels: 0.011–0.038 under 40 m.
- Cause, measured on the labels (`outputs/e2/label_vs_lidar.py`, the 10 train logs, CAM_F0 keyframes, static pixels,
  own sweep): the v4 field labels are short at 10–80 m, bias −1.5 % (10–20 m), −3.1 % (20–40 m), −3.0 % (40–80 m),
  with |rel| a little worse than the original labels under 40 m (0.0215 vs 0.0194 at 10–20 m, 0.0378 vs 0.0332 at
  20–40 m), and much better beyond 40 m (0.042 vs 0.087 at 40–80 m, 0.045 vs 0.130 at 80+ m). The own sweep is in
  the field fit, so this is not even held out. The model's extra short bias matches the label bias. The 2026-12-16
  refit study already saw −1 to −2 % at 10–40 m held out; its guess, that the z-buffer of accumulated sweeps keeps the
  nearest return, is still unchecked. Not fixed.
