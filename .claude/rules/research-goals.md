# Project Goal & Standing Constraints

## North star

Build on Instant NuRec's feed-forward Gaussians as **one scene representation shared by several
autonomous-driving tasks**, trained to hold across sensor rigs:

1. **Geometry that transfers.** Metric depth scale and shape that hold on rigs the model was not
   trained on. Every downstream task reads positions from the Gaussians, so a scale error hurts
   all of them.
2. **HD maps.** Road-surface and road-marking Gaussians that initialise RoGS in PseudoMapTrainer,
   and geometry that mapnn can consume.
3. **Occupancy.** 3D semantic occupancy derived from, or trained on, the same Gaussians.
4. **Simulation.** Static and dynamic layers plus sky that render well from novel views and
   initialise NuRec per-scene refinement.

When a change is ambiguous, prefer the option that keeps the representation shared over the one
that adds a task-specific branch.

## Where the repo actually is

Be accurate about this in every plan and report. Sources: `docs/PMT_FINETUNE.md`, `docs/TRAINING.md`,
`README.md`.

| Capability | Status |
|---|---|
| Feed-forward static + dynamic 3DGS, sky cubemap, per-camera ISP from NCore V4 | implemented (upstream) |
| Released profiles `pa-front`, `pa-multiview` (1/3/5 cameras, 504×280, T=18), `pq-front` | implemented (upstream) |
| Two-phase dense front-camera training | implemented (upstream) |
| Upstream random 1/3/5-camera, 12/16/18-frame multiview curriculum | **not in this repo** |
| Fine-tune on non-NCore logs (`PMTIndexDataset`; the exporter handles AV2, nuScenes and Waymo) | implemented. AV2 pilot done: 2 epochs, val PSNR 22.99, but `last.ckpt` holds step 9000 of 9820. AV2 + nuScenes (`pmt_av2_nusc.yaml`) done 2026-11-21: 2 epochs, final step 2454 saved, val PSNR 21.56; road test level with step 9000, next-frame render −0.7 dB PSNR but LPIPS now beats hold (confounded vs the pilot). AV2 + nuScenes + Waymo on geo splits (`pmt_geo_av2_nusc_waymo.yaml`, 2026-11-21): indexes built, Waymo path smoke-tested only; 5-class head since 2026-11-22; **not trained yet.** |
| 8-class semantic head (+ LANE, CROSSWALK, BOUNDARY) | implemented, dropped for the next run (2026-11-22). Class IoU vs LiDAR on 7fab: CROSSWALK 0.00–0.09 (RoGS 0.69). At step 9000, LANE is argmax on 0.4–1.1% of pixels and CROSSWALK on ≤ 0.1%. BOUNDARY not reported. |
| HD map: ROAD Gaussians vs LiDAR road (road test, 3 AV2 logs) | measured. Height reaches the MoGe-label level (median \|dz\| 0.025–0.039 m). IoU is 2–4 points below step 1000. Likely cause (2026-11-22): the LiDAR GT includes boundary points. Against GT road surface, step 9000 is ahead on all 3 logs (single seed). |
| RoGS training initialised from these Gaussians | **not reported here.** Do not claim it. |
| Multi-rig geometry | **planned** (`PMT_FINETUNE.md` §3). Zero-shot range ratio is 0.47 (Waymo) to 1.01 (HRDX). Waymo moved into training (geo split) 2026-11-21; HRDX is the held-out rig. |
| Index export for DDAD / KITTI | **not implemented** |
| OpenScene index (geo-split runs, 8 cameras, MoGe-3 depth, annotated boxes) | implemented 2026-11-23 (`scripts/index/export_openscene.sh`); M2F masks in since 2026-11-24 |
| Motion head supervised by cuboid tracks on PMT data (`PMTIndexDatasetConfig.cuboid_tracks`, `pmt_openscene_motion.yaml`) | implemented 2026-11-23, default off; **not trained yet**. Every earlier PMT fine-tune skipped `primitive_velocity` (no tracks) |
| Varying camera count or aspect from step to step in training | camera count verified (7 ↔ 6 at batch 1, AV2 + nuScenes smoke, 2026-11-20). **Aspect unverified**: always 504×280. |
| Save on train end | fixed 2026-11-20 (`training/run.py::_StepCheckpoint`) |
| Occupancy: head, GT loader, metric | **not implemented.** `KelvinStaticLayer.voxelize` merges Gaussians; it is not occupancy. |
| Simulation export: PLY, sky, dynamic `.npz`, calibrated preview / video | implemented (upstream) for NCore. Since 2026-11-24, `run_inference.py --checkpoint` also loads a fine-tune's `.ckpt`, and `--index-path` runs PMT index logs (AV2 / nuScenes / Waymo / OpenScene) through the same chunk, merge and export path, with pinhole preview and video. Smoke-tested on one geo-val log per dataset; no eval. |
| Interactive viewer of exported scenes (`tools/viewer.py`, viser) | implemented 2026-11-24: server-side 3DGUT render matching the preview render; rgb / semantic / depth / opacity, class filter, dynamic time slider, context-camera frustums |
| Next-frame render on AV2 (static pixels) | measured. Step 9000: 19.43 dB vs hold 17.14. LPIPS still favours hold. |
| `--proximity-render`: merged-scene render that takes each view's colour from the copies made nearest it (static layer + sky only) | implemented 2026-12-14, default off; viewer mode "rgb (proximity)" via the `.proximity.pt` sidecar. Validated on 5 OpenScene geo-val logs with the step-2000 reproj fine-tune (`PMT_FINETUNE.md` §5): vs the single pass +1.34 dB on moving held-out frames, vs the merged export +2.14 dB; stopped −0.12 dB. Single seed; released weights, other rigs and off-trajectory views not measured. The PLY itself does not improve. |
| Presence-selection split (`decoder.presence_split`, `loss.render_local`): a trained presence channel in place of the own-last passes | implemented 2026-12-14, default off; **smoke only, not trained.** Arm and control configs prepared, not launched (`PMT_FINETUNE.md` §5). |
| pq-front fine-tune: the training composition builds the point-query decoder (`KelvinPointQueryCADecoder._decode_gaussians`: sparse Gaussians split static / dynamic by source pixel), from the released pq checkpoint with `init_full_keep_heads`; `--index-path` and E2 (`E2_MODEL=pq-front`, `outputs/e2/run_one_pqfront.sh`) take pq-front (`pmt_openscene_full_sweeps_pqfront_lora_r128_outside_reproj.yaml`) | implemented 2026-12-16; **trained 2026-12-17**: run `pmt-openscene-full-sweeps-pqfront-lora-r128-outside-reproj-8ep`, 4 GPUs, 2000 steps (~21 h on shared GPUs), step 2000 saved; val/psnr 22.21 (peak 22.34 at step 1500; CAM_F0 at 784×448, not comparable with the front3 run's 20.49). E2 at step 2000 (`outputs/e2/pqfront-full-reproj-2000_T18`) against released pq-front, same rows and mask: val outside 20.39 → 22.65 dB (+2.26, 12/12 logs up), inside 21.49 → 23.79, train outside 17.42 → 19.27 (10/10); depth \|rel\| 0.35 → 0.05 (val), the ×0.57 scale error is gone. Merge diagnostic (CAM_F0, T = 18, logs 00885 / 01008 / 02778, `outputs/merge_diag/pqfront-{released,full-reproj-2000}_T18`): merged scene (m5vox) +2.32 / +1.11 / +1.79 dB raw, but the merge gap (single − merged) grows by 0.12–0.28 dB. Against the pa-multiview front3 reproj run at step 2000 on CAM_F0 (confounded: model, 1 vs 3 cameras, 784×448 vs 504×280): E2 val outside +2.03 dB (12/12 logs), depth \|rel\| level (0.048 vs 0.050); merged scene +0.5 to +0.9 dB. Single seed. Merged exports with CAM_F0 videos (10 overfit10 logs, box-track motion): `outputs/predict/openscene-full-pqfront-reproj-2000`. Dense decode bit-identical before / after; train vs inference pq Gaussians agree on real frames (regular grid same pixels, median 3 cm; ROAD sets Jaccard 0.996); 1-GPU smoke + resume at batch 2, T = 18, 784×448: losses finite, peak 78.1 GB. Released pq-front **and** pa-front under-predict OpenScene CAM_F0 distance ×0.57 (one window, one log; pa-multiview reads CAM_F0 at 0.05–0.08 \|rel\| on E2), so released pq-front E2 depth \|rel\| is 0.33–0.35 (baseline arm `outputs/e2/pqfront-released_T18`, the front3 arms' 22 logs, 2026-12-17: val outside PSNR 20.39, inside 21.49). E2 runs pq-front with `--include-dynamic --motion-source learned` like pa-* since 2026-12-17; on the one log run both ways this moved PSNR +0.10 dB outside, depth \|rel\| −0.008. `--include-dynamic` for pq-front (2026-12-17, inference): each sparse Gaussian moves with its source pixel's learned flow or track warp. pa-front dynamic layer bit-identical before / after (learned and tracks); on one OpenScene window (27 dynamic tracks) the pq train and inference dynamic layers agree (99.9% same source pixels, median 1.7 cm), and pq's learned motion matches pa-front's (median 0.10 m), but **both released models' learned motion misses the annotated boxes by more than the boxes move** (median endpoint error 1.5–1.9 m vs 0.74 m box motion per 0.5 s). CLI `--index-path --include-dynamic --merge --render-preview` on one geo-val log (2 chunks): exit 0 with both motion sources; learned motion moves the MOVABLE Gaussians at a median 8 m/s for pq-front and pa-front alike (tracks: 0.15 m/s), and both previews show a smeared car in front of the ego that the tracks run does not. Learned motion is not usable on OpenScene; use `--motion-source tracks`. |
| pq-multiview profile (`pretrained.py`, `--model pq-multiview`): the pq-front weights unchanged on 1 / 3 / 5 cameras at 784×448 (no weight is camera-specific: the affine token is shared, the camera token is pose + FoV); training config `pmt_openscene_full_sweeps_pqmv_front3_lora_r128_outside_reproj.yaml` (front3 recipe at 784×448, batch 1 × 4 GPUs, lr 4.0e-5) | implemented 2026-12-17; **not trained**. CLI on one geo-val log with CAM_F0 / L0 / R0 (2 chunks, `--include-dynamic --merge --render-preview`): exit 0, peak 21.5 GiB; the preview shows side-camera floaters in front of the front view (zero-shot; the released heads saw only the front camera). Training mechanics at T = 4 (12 views, scratch config): 3 steps + resume 3, every loss finite, 35.6 GB; full-size smoke at the run's per-GPU load (T = 18, 54 views, batch 1, 1 GPU, `pmt_openscene_pqmv_lora_r128_reproj_smoke.yaml` + `_resume`, 2026-12-17): 3 steps + resume 3, all 22 train columns finite, val/psnr 14.87 → 14.92 (smoke only, no eval); peak 117.4 GiB allocated (torch), so on a 140 GiB H200 it fits only where other jobs hold under ~20 GiB; a 2-GPU DDP probe of the full config (6 steps, random scenes) peaked at 122.1k MiB per rank. The first 4-GPU launch (2026-12-18, 122.9k MiB free per GPU) OOMed on rank 0 in step 2: ranks 1–3 each open a 616 MiB CUDA context on GPU 0 (`model/backbone/sky.py` builds a buffer on `cuda` before the rank's device is set). Fixed the same day (`training/run.py` sets the device before the model is built); a 4-GPU check of 20 steps + validation + save then ran clean at ~94 s/step, with at least 756 MiB free on every GPU beside the 20 GiB job. Zero-shot E2 baseline `outputs/e2/pqmv-released_T18` (front3 arms' 22 logs, CAM_F0 / L0 / R0 targets, 2026-12-17): val outside PSNR 18.20, inside 18.61 (mean over logs), depth \|rel\| 0.41–0.42; train outside 16.16, inside 17.80. On CAM_F0 the side cameras cost PSNR against pq-front alone (`pqfront-released_T18`, same rows): val outside 20.39 → 18.98, inside 21.49 → 19.27, train outside 17.42 → 16.55; lower on all 22 logs, depth \|rel\| +0.05–0.09 (the E2 mask is labels-only, but its coverage counts every context camera, so pq-multiview's CAM_F0 mask is a little larger: mean kept fraction 0.69 → 0.70 inside, 0.45 → 0.50 outside; one run per arm). Zero-shot, adding cameras to pq-front hurts the front view. |
| OpenScene depth labels re-fitted to accumulated LiDAR, unsupported or conflicting pixels masked (`tools/index_export/field_depth.py`, `scripts/index/export_openscene_field.sh`; tree `geo/openscene_sweeps_field{,_T18}/train`, front3 only; config `pmt_openscene_full_sweeps_pamv_front3_lora_r128_outside_reproj_field.yaml`) | implemented and exported 2026-12-17, re-exported as v3 and v4 2026-12-18 (`PMT_FINETUNE.md` §6); trained only as the pq-front twin (below), the front3 and pq-multiview configs **not trained**. Masked pixels are written as 0, which the depth losses ignore. Three masks, in order: LiDAR support < 0.9 (4.9 % of label pixels, 48.6 % at 80–150 m); conflict with the LiDAR > 0.15 (7.5 %); and a per-image quality filter, which writes 9.3 % of images all 0 (7.7 %). v4's filter is the subset of DVGT's the user chose (`tools/index_export/quality_filter.py`: abs rel / δ, scale, LiDAR count; v3 used all of DVGT's, 11.7 % of images): DVGT's shift, valid-ratio and uv-std criteria did not predict worse labels on 1,809 sampled images. Masked in total 20.1 % (14.6 % at 1–10 m, 68.5 % at 80–150 m). Static pixels are fit to the accumulated LiDAR plus the own sweep unfiltered: without the own sweep, the first export saw through movers the segmentation calls OTHERS (2.83 % vs 0.84 % for the original labels under 10 m, 41 runs). The loader on the T18 tree gives the same rgb, flags and semantics, and only the depth differs. A visual check shows inherited LiDAR artifacts: see-over at near objects, halos around poles and trunks, and glass or foliage pushed farther. Under 40 m, field and original disagree by more than 1.5× on 2.0–5.2 % of kept pixels (41 runs, v2). The v3 / v4 masks remove the see-over, foliage and most glass, but on 12 keyframes pole halos with only pole returns, vehicle edges, and an OTHERS-labelled ego blob at the bottom of L0 / R0 remain; no fix for those is built. The pq-multiview twin (`pmt_openscene_full_sweeps_pqmv_front3_lora_r128_outside_reproj_field.yaml`, 2026-12-20) passed a T = 4 one-GPU smoke (3 steps + resume 3, all losses finite with all-0 images in the batch); smoke only, the full-size smoke was not run. The pq-front twin (`pmt_openscene_full_sweeps_pqfront_lora_r128_outside_reproj_field.yaml`, run `...-pqfront-lora-r128-outside-reproj-field-8ep`, 2000 steps, 2026-12-21) against the reproj run at step 2000, same protocols: E2 level (val outside +0.05 dB, CI [−0.12, +0.21], 5/12 logs; train outside −0.06, 3/10); merge diagnostic merged scene +0.23 / +0.72 / +1.14 dB on logs 00885 / 01008 / 02778 and merge gap 0.97 → 0.97 / 1.21 → 0.89 / 1.86 → 1.47 (released pq-front: 0.71 / 1.09 / 1.58). Single seed, three merge logs; E2 depth \|rel\| is scored against the original labels. Merged CAM_F0 videos: PSNR vs the camera +0.11 to +1.25 dB on all 10 train logs. Rendered depth vs each target's own LiDAR (`E2_LIDAR=1`, 2026-12-21): on val logs **worse under 40 m** (median \|rel\| inside 0.044 → 0.051, CI [+0.002, +0.013]; bias at 20–40 m −2.7 → −5.3 %), better beyond 80 m on train logs (0.175 → 0.082). Cause: the v4 field labels themselves are 1.5–3 % short at 10–80 m against the own sweep (`outputs/e2/label_vs_lidar.py`); not fixed. |
| Tests for this branch's additions | CPU unit tests cover some additions, among them the opacity-ramp work (`tests/test_presence_split.py`, `test_local_render.py`, `test_proximity_render.py`, 2026-12-14). Coverage of the rest of the branch was not re-audited when this row was updated. |

Never describe an unbuilt capability as existing, in code comments, docs or a report. If a plan
depends on one, call it a prerequisite.

## Roadmap

From `PMT_FINETUNE.md` §3. The order is agreed. Do it before any long run:

0. **Save on train end**, which closes the `last.ckpt` gap. Prerequisite for every later run.
1. **Export DDAD indexes, then a DDAD-only smoke run** (6 cameras, 1936×1216).
2. **Verify varying camera count and aspect** through the training path from step to step.
3. **Short AV2 + nuScenes + DDAD probe** for peak memory and s/step.
4. Then the multi-rig fine-tune, with HRDX held out as a rig (Waymo trains on its geo split since
   2026-11-21, user decision).

Occupancy and simulation work comes after step 4 unless the user reorders it. Both read the same
geometry, and that geometry does not yet transfer across rigs.

Open decisions belong to the user. Do not settle them inside a code change:
- held-out rigs (decided 2026-11-21: Waymo in training on its geo split, HRDX held out);
- keeping the 8-class head (decided 2026-11-22: the next run trains the released 5-class head; map classes
  are assigned after the fact by projection + voting or RoGS optimisation, which is not built yet);
- initialising from step 9000 or from the released weights;
- the GPU budget.

## Standing constraints

**Do not break the released contract.**
- Released checkpoints must still load with `strict=True` into `KelvinStaticCore`.
- The public CLI must produce the same outputs for the same inputs.
- New behaviour goes behind a default-off config field, as `init_full_keep_heads` and
  `n_semantic_classes` do.

**Comparability outranks novelty.** The road test, the render eval and the zero-shot diag are
protocols. A change to the input crop, the frame selection, the static mask or the sample set
invalidates every earlier number. The 2026-11-19 crop bug moved the depth scale silently, and the
"−0.47 m overshoot" it produced was read as a model effect for days. Announce such changes, date
them, and re-run the baseline. See `experiments.md`.

**Geometry before tasks.** A downstream metric (road IoU, occupancy IoU, render PSNR) sits on top of
depth scale. Check the geometry read before attributing a task-level change to the task head.

**Readout before new head.** For a new task, first try reading it out of the existing Gaussians
(semantic argmax, densities, voxelisation) with no training. That is the honest baseline for "does a
trained head help", and it costs no GPU.

**Labels are partial by construction.**
- Semantic masks exist for AV2 and nuScenes only. Depth exists on 2 Hz keyframes only.
- A missing label is ignored (`semantic_class = 255`) or its loss weight is 0. It is never filled
  with a class.
- Missing data must not crash a batch or silently drop a sample.

**Held-out stays held out.**
- HRDX is the held-out rig. Waymo has MoGe-3 labels since 2026-11-20 and trains on its geo split; its
  geo-test segments stay held out.
- Geo splits (PMT / mapnn "near" lists) are the split of record for comparisons with PMT and mapnn.
- The AV2 test split (103 logs) is held out.
- Split by whole log, never by frame.

**One loader for non-NCore data.** Extend `PMTIndexDataset` and its exporter (`tools/index_export/`). Do not add a
parallel dataset class per source; its training contract is the one that was checked.
