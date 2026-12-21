# tools/gfm: Gaussian FM slices (G-05b: SAM3 labels lifted onto the B0 Gaussians, arm B3b)

Research code for the Gaussian FM plan. Nothing under `instant_nurec/` imports it, and this slice changes nothing
there. The plan this code executes is `.omc/plans/ralplan-g05b-sam3-lift.md`.

B3 is training-free. SAM3 text-prompted masks on the nuScenes keyframe images are lifted onto the B0 Gaussians. Plan v1
(2026-12-04) calls this arm B3b: feed-forward Gaussians, contribution-weighted lifting, here with the SAM3 teacher only.
B0 is the geo fine-tune at step 2576, exported per keyframe window. Lifting is a contribution-weighted vote:
gradient back-projection through the training renderer (gsplat 3DGUT), after arXiv 2411.15193.

**Status:**
- **B3 on eval-10 is a pipeline shakedown.** Its numbers are preliminary, single run and training-free.
- **The B1 vs B3b verdict is not run.** B1 (G-05) does not exist yet. `eval/verdict.py` is written and tested,
  and waits for B1's per-point files.

## Pipeline, in order

All commands run from the repo root in the `sjy-inurec` env, except `sam3_cache.py` (the `sam3` env). Long steps
run detached (`setsid nohup … > outputs/gfm/logs/<name>.log 2>&1 &`) on a GPU with free memory (the GPUs are
shared).

**Host RAM is shared too.** One 512 GB cgroup holds every process of the account, training runs included. Read
`/sys/fs/cgroup/memory.current` before launching parallel jobs and keep them well under the headroom.

Typical sizes per process:
- `points.py`: ~15 GB per scene;
- `e_occ.py`: 15-23 GB;
- `lift_scene.py --modes all`: 15-20 GB;
- `a4.py`: ~8 GB.

On 2026-12-04, 16 `points.py` shards plus 12 `e_occ.py` processes filled the cgroup. The OOM killer took a training
run's DataLoader worker, and that run lost about 3 h of progress.

| Step | Command | Reads | Writes |
|---|---|---|---|
| 0a | `python tools/gfm/classes/check_maps.py` | `classes/class_list_v{0,1,2}.yaml`, `classes/map_*.yaml` | exit code |
| 0a | `python tools/gfm/scenes.py` | `data/index/geo/nusc/{train,val}`, nuScenes `log.json` / `scene.json` | `scenes/{dev,eval10,eval99}.txt` |
| 0b | `sam3_cache.py --scenes scenes/dev.txt scenes/eval10.txt` (default `--class-list classes/class_list_v2.yaml --out /home1/irteam/data/gfm/sam3_cache_v2`; `--estimate N`, `--check`) | keyframe images | `<cache>/<scene>/<CAM>/<t_us>/{sem,score}.png`, `meta.json`, `pixel_share.{csv,json}`, `estimate.txt` |
| 0c | `python tools/gfm/export_b0.py --scenes <list> [--skip-existing]` | step-2576 checkpoint, index pickles | `outputs/gfm/b0_export/<run>/ply/nusc-<scene>/…_chunk{i}.{ply,dynamic.npz,cameras.npz,sky.npz}`, `manifest.json` |
| 0c | `python tools/gfm/check_windows.py --scenes <list>` | export | exit code |
| 2 | `python tools/gfm/cameras.py --check --scenes <list>` | export, index | exit code |
| 1a/1b | `python tools/gfm/merge_replay.py --scenes <list>` | export | `outputs/gfm/merged/<scene>/{merged.npz,replay.json}` |
| 1c | `python tools/gfm/f0_check.py --scenes scene-0002,scene-0315` | merged, F0 (`PseudoMapTrainer/RoGS/output/inurec_road/ffcgv_geo_nusc`) | `merged/<scene>/f0_check.json` |
| 3 | `python tools/gfm/check_lift.py` | synthetic scenes | exit code |
| 4 | `python tools/gfm/align_check.py --scenes <list> --every 2 [--controls] [--rejudge]` | export, images | `outputs/gfm/align/<scene>[_shift\|_focal].json` |
| 3(d) | `python tools/gfm/lift_scene.py --scenes scene-0002 --labels b0 --modes own` | merged, export | `outputs/gfm/b3/scene-0002/roundtrip_b0.{npz,json}` |
| 5 | `python tools/gfm/lift_scene.py --scenes <list> --modes own` then `--modes all` | merged, export, SAM3 cache | `outputs/gfm/b3/<scene>/b3.{npz,json}` (the two passes merge into one file) |
| 8 | `python tools/gfm/a4.py --scenes <list>` | merged, b3.npz, SAM3 cache | `outputs/gfm/b3/<scene>/a4.{npz,json}` |
| 6 | `python tools/gfm/eval/frame_sanity.py`, `eval/points.py`, `eval/e_sem.py`, `eval/e_occ.py`, `eval/e_con.py` (each takes `--scenes`, `--hist own\|all`, `--tau-w`, `--hist-file`; see each docstring) | b3 / a4, merged, nuScenes, Occ3D | `outputs/gfm/points/<arm>/…`, `outputs/gfm/eval/<arm>/…` |
| 7 | `python tools/gfm/eval/verdict.py …` (B1 vs B3b, delta = 1.0 mIoU point) | both arms' E-sem files | verdict JSON. Waits on G-05. |
| diag | `python tools/gfm/eval/teacher_gt.py --scenes <lists> [--cache <root>] [--arm <arm>]` then `--report` (SAM3 label at each depth-visible LiDAR point vs lidarseg / Occ3D; with `--arm`, the same points' lifted labels) | SAM3 cache, nuScenes, Occ3D, points | `outputs/gfm/eval/teacher_gt/<cache dir>/<scene>.json`, `outputs/gfm/vis/teacher_vs_gt_<cache dir>.png` |
| diag | `python tools/gfm/eval/coverage.py --scenes <list> [--every 8]` then `vis.py --scene all --what coverage` (why the E-sem density readout leaves points unlabelled: labelled / Gaussian near but density ~0 / only unlabelled Gaussians near / nearest 0.3-1 m / nothing within 1 m; checked against `pred`) | b3, merged, points, nuScenes | `outputs/gfm/eval/<arm>/coverage/<scene>.{npz,json}`, `outputs/gfm/vis/<scene>/k<k>_coverage.png`, `outputs/gfm/vis/coverage_why_unlabelled_all_scenes.png` |
| vis | `python tools/gfm/vis.py --scene <scene> --k <keyframe> [--what images,lidar,occ,bev]` | merged, b3 / a4, SAM3 cache, nuScenes, Occ3D | `outputs/gfm/vis/<scene>/k<k>_<what>.png` |
| vis | `python tools/gfm/vis.py --scene all --what prompts` (SAM3 labels from the v0 vs the v1 prompts, middle keyframe of each dev + eval-10 scene, six cameras) | both SAM3 caches, images | `outputs/gfm/vis/<scene>/k<k>_prompts.png`, `outputs/gfm/vis/prompts_v0_v1_front_all_scenes.png` |

Each script's docstring holds its full contract. Tests (CPU): `tests/test_gfm_{blocks,hist,classes,verdict,eval}.py`.

## Files

- `blocks.py`: `KeyframeBlocksPMTIndexDataset`, a `PMTIndexDataset` subclass (C-subclass). Context = 8 consecutive
  keyframes of the reference camera per window, using F0's `windows(K, 8)` rule. `export_b0.py` swaps it in for one
  `instant_nurec.cli.main` call.
- `common.py`: paths, the B0 checkpoint, scene lists, `chunk_plys` (the newest run's per-window PLYs) and provenance
  (`sha256_file`, `git_state`).
- `gsplat_env.py`: a separate gsplat JIT build with 3, 4, 17 and 32 channels in `.cache/torch_extensions_gfm`. The
  shared build has 3 and 4 only and is never touched. Import it before anything imports gsplat.
- `hist.py` (numpy): histogram readouts. `p`, `weight`, `unknown` = weight < tau_w, entropy and labelled share.
- `lift.py`: the lifter.
  - Per image, every Gaussian gets a zero 32-channel colour. sum(render x Y) is backpropagated, and the gradient is
    the contribution-weighted label histogram.
  - Y = one-hot class x (native / render width)^2. Channel 31 = every non-ego pixel.
  - Renderer: the training renderer's gsplat settings (3DGUT, eval3d) with explicit pixel rays (j + 0.5 - cx) / fx.
  - Culling: per image, only Gaussians inside the sphere-vs-frustum-plane bound are rendered (`in_frustum`,
    R = 3.5 sigma_max).
- `lift_scene.py`: B-own and B-all, the Step 3(d) round trip, per-window labels for E-con, and run statistics.
- `cameras.py`: native lifting cameras (pose from the index rig, native K), the context K through
  `CameraSubsampler`, and the native ego mask.
- `merge_replay.py`: the offline ownership merge (`compute_frustum_ownership_mask`, max_diff 5 m) and Step 1b source
  attribution (`static_src_*`).
- `f0_check.py`: like-for-like depth check against F0.
- `align_check.py`: image alignment.
- `a4.py`: the source-pixel label arm.
- `sam3_cache.py`, `scenes.py`, `classes/`: SAM3 teacher cache, scene lists, class list v0 and the maps to
  nuScenes-lidarseg (16) and Occ3D (17 + free).
- `eval/`: per-point files (the B1 interface), the point vote, E-sem, E-occ, E-con, frame sanity, and the verdict.

## Conventions

- **Worlds.**
  - PLY world = index world - `world_origin`, where `world_origin` = the index rig's first ego translation.
  - The index world is nuScenes global with each ego pose's z replaced by the pitch-integrated z
    (`tools/index_export/pitch_z.py`, since 2026-12-05; nuScenes' own ego z is 0 everywhere). `common.INDEX_DIRS`
    reads `data/index/geo/nusc_pitchz`, and `eval/nusc_io.load_nusc` patches the devkit's poses the same way, so
    LiDAR and Gaussians share one frame. The `eval/check_frames.py` checks confirm the index and devkit poses agree.
  - F0's RoGS world maps to the index world through F0's `ref_pose`.
- **Pixels.**
  - Pixel j's ray is (j + 0.5 - cx) / fx, the ncore convention the dataset and renderer use.
  - `cameras.py --check` pins it against the dataset's rays to 6.5e-8 rad.
  - F0 uses (j - cx) / fx, with its own principal point.
- **Labels.**
  - Class index = channel, per `class_list_v2.yaml` (28 classes; the same names and order as v0 and v1, whose caches
    and outputs are kept: `/home1/irteam/data/gfm/sam3_cache{,_v1}`, `outputs/gfm/sam3v{0,1}/`). `common.py` names
    the class list and cache every script reads.
  - SAM3 prompts (v2 = v1 with v0's prompts for traffic_cone and construction_vehicle): several per class; a pixel
    takes the class of the highest-scoring instance over all prompts.
  - 255 = no SAM3 mask. Ego pixels are excluded everywhere.
  - Per Gaussian, 254 = unknown (labelled weight < tau_w = 1 native pixel of area).
- **Arms** are named `<hist-file>-<own|all>-tau<w>`, e.g. `b3-own-tau1`. B-own is primary.
- **E-sem readout** (plan v1 §7). `pred` = known Gaussians' opacity x kernel within 0.3 m, no fallback (the main
  number). Secondary: `pred_r010`, `pred_r020` (0.1 / 0.2 m) and `pred_fallback` (0.3 m plus the nearest known
  Gaussian within 1 m, the approved plan's readout). Unknown and uncovered points count as misses in every one.

## Decisions and deviations (dated)

User decisions:
- **2026-12-03.** Plan approved; code in `tools/gfm`; non-inferiority margin delta = 2 mIoU points.
- **2026-12-04, after plan v1.** Margin delta = 1.0 mIoU point (plan v1 §10). This run finishes as B3b with the SAM3
  teacher; the 89 holdout scenes get labels only after G-03 assigns the teacher per class. SAM3 prompts follow the
  user's prompt reference and the nuScenes-lidarseg / nuScenes class definitions (`classes/class_list_v1.yaml`
  lists each prompt's source and every departure from the reference). The prompt list was fixed before any v1 label
  was compared with ground truth (plan v1 §4.7).
- **2026-12-04, prompt list v2 (provisional).** After the teacher-vs-lidarseg comparison of v0 and v1 on the 12 dev +
  eval-10 scenes (`eval/teacher_gt.py`; mIoU 52.3 vs 58.8) and the side-by-side figures (`vis.py --scene all --what
  prompts`), the user chose v1 except traffic_cone and construction_vehicle, which keep v0's single prompts
  (`classes/class_list_v2.yaml`). Not fixed: 12 scenes are too few. Compare the lists side by side again before the
  99-scene run, on scenes outside the holdout. This choice used lidarseg on eval-10, so eval-10 E-sem numbers on v2
  are not independent of it. Recorded in the plan doc §6.
  - Keyframe blocks are a subclass here. Integration into `instant_nurec/` behind a default-off field comes later.
  - B1's E-con is not reported. Result JSONs stay out of git.
- **2026-12-05, pitch-integrated ego z (protocol change).** nuScenes ego poses have z = 0 everywhere (attitude
  kept), so on a slope each window was placed at the wrong height. On the 12 dev + eval-10 scenes, LiDAR road heights
  of different keyframes over one 1 m cell spread 0.6-2.0 m on the six scenes that climb 1.8-11.8 m. With
  PseudoMapTrainer's pitch integration (`tools/index_export/pitch_z.py`, equal to PMT's `ego_z.json` on all 1.52 M
  shared poses) the spread is 0.06-0.19 m. Median |dz| of ROAD Gaussians to the LiDAR road is then 0.04-0.08 m on every
  scene, against 0.24-0.37 m on the four steepest before. The user chose to re-run G-05b on these poses: index
  `data/index/geo/nusc_pitchz` (`PITCH_Z=1 scripts/index/export_nusc.sh`, every other pickle field unchanged), same
  checkpoint, SAM3 cache, scenes and scorers. Every G-05b number before this date is on z = 0 poses: those outputs
  are in `outputs/gfm_z0/` and `results/gfm/G-05b_z0/`, and are not comparable with later ones. F0 (Step 1c) was
  made by PMT on z = 0 poses, so it is no longer like-for-like; its check is recorded, not gated.
- **2026-12-04, Step 1c.** The binding gate is the per-Gaussian paired ratio, which passes on both scenes. The
  rendered cross-check missed one bin by 0.0002: scene-0002, 0-10 m, 1.0102. The miss is recorded, not gated.
  - Its cause is the network's predicted distances under F0's PMT crop/resize.
  - Evidence: rendering our positions with F0's shapes gives 1.0089; F0's positions with our shapes give 1.0000.
- **2026-12-04, Step 4.**
  - Per image, integer-shift PSNR is noise at native resolution: the curve varies by 0.3-1.6 dB over +-4 px, and
    60/60 exported images were flagged.
  - The check therefore takes the sub-pixel edge-NCC peak per 3 x 3 region, and its median per camera over the
    images.
  - A camera passes iff the median over its regions is <= 2.5 native px. The worst region is reported, not gated.
  - Measured on 12 scenes: exported cameras <= 1.81 px. Controls on scene-0002: >= 3.31 px (3 px shift),
    >= 2.69 px (1 % focal).
  - Every camera has a systematic offset of about 1-2 native px (~0.5 px of the 504 x 280 input). It is only partly
    explained by the dataset's `align_corners=True` resize to 504 x 284. It is a known B3 property; B1 projects
    points and is unaffected.

Made in this run, with evidence:
- **Ownership frustums for the shifted last window** = all T x V views, as F0 does
  (`PseudoMapTrainer/RoGS/scripts/inurec_road_prune.py`, docstring lines 14-15). The plan's read-out-only variant
  stays as `merge_replay.py --last-window-frustums readout`.
- **Culling** (`lift.in_frustum`) drops only Gaussians that cannot reach a pixel ray.
  - Twelve real images: no contributing row lost; |dH| <= 2.4e-4 on values up to 1,361.
  - The renderer itself is not bit-deterministic: two identical renders differ by ~1.6e-3, and a permutation of the
    Gaussians by ~1e-2 on a few hundred pixels.
- **Images are always rendered whole.** Tile-aligned crops were tried and rejected: 3DGUT drops Gaussians whose sigma
  points leave the image + margin, so crop renders differ from the full render by up to 0.27 RGB at the borders.
- **B-all keeps its histogram on the CPU** to fit the shared GPUs; peak 11-18.5 GB at 0.7-1.0 s/image.
- **B-all lifts every image onto the static set once.** Fixed 2026-12-04: the first B-all run added keyframes shared
  by the shifted last window and the window before it twice. That affected scene-0315 (1 keyframe) and scene-0518,
  0600, 0688 and 0916 (7 keyframes each), which were re-run. A repeated image now adds only to its window's dynamic
  Gaussians. B-own was never affected. `b3.npz` is written to a temporary file and renamed into place.
- **B-all leaves more static Gaussians unknown than B-own** (unknown share 0.38-0.64 vs 0.27-0.58 per scene).
  - On scene-0183, 9 % of the Gaussians that B-own knows fall below tau_w under B-all, and 1.7 % go the other way.
    Window 0 loses 3 %, windows 1-4 lose 9-11 %.
  - Where both arms are known, their argmax agrees on 88 %.
  - Likely cause, not verified: Gaussians of other windows that survive the ownership merge occlude window w's
    Gaussians in window w's own images.
- **Class list v0 has 28 classes**, not the plan's 27: `traffic_island` was added so that `other_flat` has a source
  class in both maps.
  - The crosswalk prompt is "crosswalk", as in PseudoMapTrainer's SAM3 prompt tests.
  - Judgement calls, commented in the YAML: curb -> sidewalk, parking area -> driveable_surface.
  - Prompts and the 0.5 threshold were not tuned.
- **Point vote (`eval/vote.py`).**
  - A point is 254 (covered, unknown) when only unknown Gaussians lie within 1 m, and 255 only when no Gaussian
    does.
  - A point inside several cameras takes the timestamp of the earliest-firing one for the dynamic layer.
  - **Backends.**
    - `points.py --device cuda` is the default since 2026-12-04: a torch hash grid (`eval/vote_gpu.py`), ~2 s per
      keyframe.
    - `--device numpy` keeps the KD-tree reference (`eval/vote.py`), 150 s or more per keyframe on a busy CPU.
    - The two agree exactly in the unit tests. On real data they differ on 3 of 81,511 points (float32 near-ties,
      4 keyframes of scene-0925).
    - Each arm is scored with one backend throughout.
  - Both backends cap the number of neighbour pairs per group of points. Dense Gaussians reach ~18M pairs within
    0.3 m per keyframe, and an uncapped process grew to 163 GB.
- **SAM3 cache build.** The first launch was stopped after 134 images; the resumed build labelled the other 2,764.
  `--check` confirms 2,898 / 2,898.

## Provenance and licensing (flagged for the user, not decided here)

- **SAM3 weights.** `facebook/sam3` from the Hugging Face hub cache,
  `models--facebook--sam3/snapshots/3c879f39…/sam3.pt`, sha256 `9999e2341ceef5e1…`, 3,450,062,241 bytes.
  - The weight snapshot carries no licence file.
  - The SAM3 code repo ships `/home1/irteam/workspace/sam3/LICENSE`: "SAM License, Last Updated: November 19, 2025".
  - **Read those terms before using the SAM3 labels, or anything lifted from them, beyond this evaluation.** Every
    B3 histogram and score derives from them.
  - `meta.json` in the cache records weights, prompts, threshold (0.5), class-list hash, code hash, git state and
    `cache_hash` `4bd832eb…`.
- **B0.** `checkpoints/training/pmt-geo-av2-nusc-waymo-2ep/checkpoints/epoch=epoch=02-step=step=2576.ckpt`, sha256
  `09d65bbd5c4fb266…`. It inherits the terms of the released Instant NuRec weights, AV2, nuScenes, Waymo, the
  MoGe-3 depth labels and the Mask2Former masks (`.claude/rules/data-licensing.md`).
- **Labels and masks used here.** The ego mask is the index's Mask2Former Mapillary-v2 masks, through
  `semantic_lut`. Ground truth is nuScenes-lidarseg and Occ3D-nuScenes, each under its dataset terms.
- **Out of git.** `outputs/`, `results/` and `.cache/` are gitignored, so exports, caches, histograms and result
  JSONs never reach git.

## Open follow-ups

- **Integrate the keyframe-block windows into `instant_nurec/`** behind a default-off config field, so that the
  released sampler and CLI outputs stay unchanged. `blocks.py` is the reference, and `tests/test_gfm_blocks.py`
  pins its behaviour.
- **eval-99 run.** Measured costs:
  - SAM3: 0.88 s/image, about 5.8 GPU-hours for 23,832 keyframe images.
  - B0 export: ~1 min/scene.
  - B-own lifting: ~0.1 s/image.
  - B-all lifting: ~0.9 s/image.
  - The GPU budget is the user's call.
- **B1 vs B3b verdict** waits on G-05's B1-SAM3 per-point files: same cache hash, same (scene, cam, t_us) set.
- **Alignment offset.** The ~1-2 px offset needs a cause, starting with the dataset resize convention and a possible
  half-pixel principal-point convention.
- **Weak SAM3 classes.**
  - "terrain" almost never fires (0.0003 % of pixels), so lidarseg `terrain` has a weak source class.
  - animal and debris are near zero.
  - other_vehicle covers 0.32 % of pixels yet fires in 61 % of images, which looks like false positives.
- **eval-10 has one adverse-weather scene** (scene-0600, rain) and no night scene.
- **E-con at other tau_w** needs the full-window histograms stored. Only their tau_w = 1 argmax is kept now.
- **`ralph verify` gate.** It reports volatile pytest output of 3 tests that already failed at baseline as new
  (`test_cross_window`, `test_render_preview`, `test_system_export_banner`, none touched here).
