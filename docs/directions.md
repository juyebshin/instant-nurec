# Directions: a merged scene that renders as well as a single chunk

Written 2026-12-02. Three directions for the background noise of `run_inference.py --merge` exports (buildings and
trees that shake along the trajectory). **None is built.** All start from the diagnostic below, which covers
one log, one camera and one checkpoint.

## Step 0: the Gaussian-centric foundation model plan

**Research starts here:** [Gaussian-centric foundation model: plan v0](https://claude.ai/artifact/XXULZgRV5NMkahrM2mx1Db)
(owner SJY, written 2026-12-02; the same text is `claude/gaussian-fm-plan.md` in the [SJY] Research project). Read
its sections 1–4 before any task here. It sets the goal (one feed-forward Gaussian set that is both sim-grade and
label-grade, offboard, LiDAR-anchored, no 3D annotation), the evaluation harness `gfm_eval`, the baselines
(B0 current fine-tune, B1 LiDAR + SAM3 projection, B2 OmniRe), tasks G-01 to G-13, and the gate on 2026-12-23.

The directions below sit inside that plan:
- **G-08 (merge with attribute fusion)** replaces frustum-ownership pruning. Direction A is the geometry side of
  the same merge; the findings below (which chunk to trust, colour) apply to it.
- **E-cmp** (position offset and disagreement on overlapping windows) is the consistency readout; the diagnostics
  below are an early, single-log version of it.
- Directions B and C (cross-chunk consistency in training, a streaming model) serve the plan's "persistent across
  windows" claim (its section 3) and come after the gate unless the plan is reordered.

## Why the merge hurts

**Diagnostic** (`outputs/merge_diag/merge_compare.py` and `compose.py`, gitignored; results in
`outputs/merge_diag/lora2216/`). Checkpoint `pmt-openscene-motion-sweeps-lora-lr10-outside` step 2216, OpenScene
log `2021.09.14.18.43.41_veh-45_00885_00952_0-133` (whole log: 17 chunks of 8 frames, gap ≤ 500 ms). The same 133
CAM_F0 context frames are rendered, static layer + sky only, from:
- the chunk the frame is a context frame of (no merge);
- the merged scene, ownership by nearest chunk only (`frustum_ownership_max_diff_m = 0`);
- the default merge (margin 5 m), without voxelisation.

| render | static Gaussians | PSNR vs GT | PSNR after a per-frame colour affine fit |
| --- | --- | --- | --- |
| single chunk | 6.7–7.9 M per chunk | 20.43 | 20.96 |
| merge, margin 0 m | 61.0 M | 16.68 | 17.47 |
| merge, margin 5 m | 84.9 M | 17.08 | 18.13 |

The voxelised export (`--n-gaussians 20000000`, 18.7 M) was not rendered: it ran out of memory under a 46 GB cap
while a training run held the rest of the GPU.

**Reading.**
- **Geometry, about 3 dB.** The gap survives a per-frame colour fit. Chunks 4–10 (the ego's turn) lose 3–4 dB;
  the last chunk loses nothing after the fit. In the frame at 65.2 s the merged church is shifted, enlarged and
  ghosted.
- **Colour, 0.5–1 dB.** `_merge_affine_matrices` keeps chunk 0's per-camera ISP affines and recolours chunk *i*
  by one 3×4 `Y_i⁻¹` fitted by least squares over all cameras, so `Aff_i · Y_i ≈ Aff_0` holds only approximately.
  On the last chunk the merge loses 2.4 dB raw and nothing after the colour fit.
- **The 5 m margin is not the cause.** It keeps 23.9 M Gaussians (+39 %) that a nearer chunk also covers, and
  renders better than nearest-only.

**Mechanism.** Ownership (`compute_frustum_ownership_mask`) gives a Gaussian to the chunk whose camera *centre* is
nearest, among chunks whose frustum contains it. For a surface ahead of the car this is a later chunk, which
predicted it from another position and angle. Any one camera then sees a patchwork of chunks, and the owner of
each patch changes along the trajectory. Whether the chunks disagree because of their poses or their depth was
tested next.

### Cause: per-surface depth disagreement, not poses (verified 2026-12-02, this log)

`outputs/merge_diag/merge_cause.py` (gitignored; results in `outputs/merge_diag/cause_lora2216/cause.json`), same
checkpoint, log and chunking.

**1. The merge's chunk poses are exact.** All 1,088 context cameras, mapped into the merge's reference frame with
the merge's own chunk transforms, against the same cameras built independently from the index poses
(rig pose × `T_cam_ego`): at most 3.3 µm and 0.024° from one constant transform. The pipeline does not misplace
chunks.

**2. No global correction of a chunk recovers the gap.** For each of the 16 neighbour pairs, chunk *i+1*'s static
layer + sky is rendered into chunk *i*'s context frames (all cameras). On pixels both chunks cover (opacity > 0.5
in both), and against the real images, corrections of chunk *i+1* are fitted by gradient descent through the
renderer: 80 Adam steps on 16 frames, scored on 16 other frames.

| mean over 16 pairs | held-out PSNR |
| --- | --- |
| chunk *i*'s own render, colour-fitted (reference) | 22.63 |
| chunk *i+1*, per-camera colour affine only | 18.90 |
| + one global scale about its mean camera centre | 18.86 |
| + a rigid correction (rotation + translation) | 18.91 |
| + both | 18.89 |

- The fitted parameters moved (scale 0.968–1.006, rotation up to 1.3°, translation up to 0.6 m) but did not
  help on held-out frames. One exception: pair 2→3 gained 0.9 dB from a 0.88° / 0.34 m rigid correction.
- The per-pixel depth ratio *d(i+1) / d(i)* on shared pixels has a median of 0.87–1.07 per pair, but its spread
  grows with distance. The middle 50 % spans about ±5 % at 10–20 m and about ±10 % at 20–40 m. Beyond 40 m it is
  20–30 % or more (pair 4→5: 0.51–1.08 at 20–40 m).

**Reading.** A pose error would be removed by the rigid fit, a per-chunk scale drift by the scale fit; neither
moves the held-out PSNR. The chunks disagree surface by surface, increasingly with range. Part of the 3.7 dB is
legitimate: a neighbour sees surfaces from another viewpoint and cannot match views it was not conditioned on.

**Caveats.** One log, one checkpoint, single seed. 80 steps per fit; the evidence is that parameters moved without
improving held-out PSNR, not a convergence check.

### Overlapping chunks do not help (2026-12-02, this log)

`merge_compare.py` again with `--chunk-overlap-frames 4` (consecutive chunks share 4 frames per camera; results
in `outputs/merge_diag/lora2216_overlap4/`, side-by-sides in `outputs/merge_diag/k0_vs_k4/`). Same checkpoint,
log, 133 CAM_F0 frames, static layer + sky. Ownership and merge settings unchanged.

| render | K = 0 colour-fitted | K = 0 raw | K = 4 colour-fitted | K = 4 raw |
| --- | --- | --- | --- | --- |
| chunks / static Gaussians before merge | 17 / 122.8 M | | 33 / 238.6 M | |
| single chunk | 20.96 | 20.43 | **21.68** | 21.05 |
| merge, margin 0 m | 17.47 | 16.68 | 17.42 | 16.60 |
| merge, margin 5 m | 18.13 | 17.08 | 17.83 | 16.82 |
| merge + voxel 20 M (= export) | not run | | **17.74** | 16.60 |

- At K = 4 the margin keeps 53.2 M extra Gaussians (vs 23.9 M at K = 0), 116.5 M after ownership, 19.1 M after
  voxelisation. The voxelised export renders as the unvoxelised merge does.
- Overlap improves the single chunk by about 0.7 dB and does not improve the merge. The single − export gap is
  3.9 dB (median per frame 3.82 dB; under 1 dB on 3 of 133 frames).
- Neighbouring chunks now condition on 4 of the same frames and still disagree surface by surface. Seeing the same
  images does not make their depth agree, so the fix is in training (B, C), not in the chunking. Ownership by
  nearest camera also throws away the extra coverage overlap gives each chunk.

Single log, single camera, single seed.

### Longer chunks (T = 18) do not help either (2026-12-03, this log)

`merge_compare.py` with `--n-frames 18` (no overlap; results in `outputs/merge_diag/lora2216_T18/`). Same
checkpoint, log, frames and merge settings. Fewer, longer chunks: 8 chunks / 7 boundaries instead of 17 / 16, as
the PAI-AV demo uses 18 frames per chunk. The checkpoint was fine-tuned at T = 8 only; the released weights were
trained at T ∈ {8, 12, 18} (paper §4.2).

| render (colour-fitted, raw) | T = 8 | T = 8, K = 4 | **T = 18** |
| --- | --- | --- | --- |
| chunks / boundaries | 17 / 16 | 33 / 32 | 8 / 7 |
| static Gaussians per chunk | 6.7–7.9 M | about 7 M | 15.7–15.8 M |
| single chunk | 20.96 (20.43) | 21.68 (21.05) | 20.22 (19.58) |
| merge, margin 0 m | 17.47 (16.68) | 17.42 (16.60) | 18.18 (16.97) |
| merge, margin 5 m | 18.13 (17.08) | 17.83 (16.82) | **18.25** (16.88) |
| merge + voxel 20 M (= export) | not run | 17.74 (16.60) | **17.88** (16.32) |
| single − margin 5 m | 2.83 | 3.85 | 1.97 |

- Fewer boundaries barely move the merged scene: margin 5 m 18.13 → 18.25, export 17.74 → 17.88.
- The gap shrinks mostly because the single chunk loses 0.74 dB at T = 18, a window length this checkpoint never
  trained on.
- Per frame, single − export: median 2.29 dB, under 1 dB on 18 of 133 frames (3 of 133 at T = 8, K = 4).
- Neither chunking change (overlap, length) fixes the merge on this checkpoint. A fair T = 18 test needs a
  checkpoint trained at T = 18 (or at varying T, as the paper does).

Single log, single camera, single seed.

### The released weights on a PAI-AV clip (2026-12-02)

`outputs/merge_diag/merge_compare_ncore.py` on the README demo clip (`000da9de-0ee5-465a-9a2d-e7e91d3016bb`, 20 s),
released `pa-multiview` 1.1.0, 3 cameras, 18 frames per chunk: **2 chunks, one boundary.** Colour-fitted PSNR over
108 frames: single chunk 24.05, merge margin 0 m 23.72, merge margin 5 m 23.44 (gap 0.61 dB). Frames within 3 of
the boundary: 24.68 vs 23.57 (−1.12 dB). The margin's extra Gaussians appear as dark floaters in front of nearby
structures. The released weights also pay for independent chunks, but this clip cannot say how much on a log like
the OpenScene one: one boundary instead of 16, 5 % margin-extra Gaussians instead of 39 %, and a different rig, data,
camera count and window length. Running the released weights on the same OpenScene log is the comparable test. Done 2026-12-02/03
(`outputs/merge_diag/released_os_00885{,_3cam}/`): the released weights are not usable there. Their single chunk
renders at 16.84 dB raw with all 8 cameras and 16.02 with 3 (CAM_F0, L0, R0), against 20.43 for the fine-tune;
chunks 0, 3, 5, 10 and 11 collapse into blur with either camera set. Their merge then loses little (3 cameras:
export 16.19 vs single 16.81, colour-fitted) because the single chunk has little detail to lose, so the released
merge cannot be compared with the fine-tune's on this log.

## Direction A: fix the merge

Post-processing in `instant_nurec/predict/primitive_merge.py`. No retraining; every existing checkpoint benefits.
Behind default-off `PrimitiveMergeConfig` fields, so `--merge` output stays the same unless they are set.

1. **Align chunks before ownership. Ruled out on this log (2026-12-02):** neither a per-chunk scale nor a rigid
   correction recovers held-out PSNR (see "Cause" above). Kept for the record. For each pair of neighbouring chunks, render both into the frames they share
   or that overlap (`--chunk-overlap-frames` already makes consecutive chunks share frames) and fit a per-chunk
   scale (or a similarity: scale + small rigid correction) that brings chunk *i+1* onto chunk *i*, chained from
   chunk 0. The model predicts distance along known rays, so the faithful correction rescales each Gaussian's
   distance along the ray of the frame that produced it. The primitive does not keep that frame; a single scale
   about one centre per chunk is the approximation, exact only for cameras at that centre.
2. **Own by observation quality, not camera-centre distance.** Score each (Gaussian, chunk) pair by how well the
   chunk saw it: the pixel footprint (distance over focal length), the angle between the viewing ray and the
   surface normal, and how central it is in the image. Give the Gaussian to the best-scoring chunk. Distance alone
   prefers a later chunk that saw the surface obliquely or at the image edge.
3. **Colour.** Fit `Y_i` per camera instead of one per chunk, or fit it on rendered overlap pixels (chunk *i* vs
   chunk 0 in shared frames) instead of on the affine matrices alone.

**Check.** The diagnostic above with the new merge. Success: the merged scene's colour-fitted PSNR moves from
17.5–18.1 toward the single-chunk 20.96 on the same frames, on this log and at least two others (one geo-val), on
more than CAM_F0. Also re-run the voxelised export and confirm the shaking is gone in the video.

**Prerequisite measurement, done.** The depth ratio between neighbouring chunks and the scale / rigid fits ("Cause"
above): median near 1, spread growing with range, no global correction helps. Item 1 does not apply; items 2 and 3
still do. Item 2 helps only as far as the chunk that saw a surface closest and most head-on also predicts it best.

**Limits.** Ownership by quality still picks one chunk per Gaussian, so two chunks that disagree on shape still
meet at a seam. The disagreement itself is removed only by Directions B and C.

## Direction B: train for cross-chunk consistency

Change the training so that two chunks of the same log predict the same surface in the same place. Needs a
training run and an eval against a baseline checkpoint (`.claude/rules/experiments.md`).

### Outside supervision, already built: what it regularises

`PMTIndexDatasetConfig.outside_supervision` (sampling `datasets/pmt_index.py::_sample_outside`, mask
`training/cross_window.py`, wiring `training/system.py::forward_losses`). Training only.

**How the loss is computed.**
1. *Frames.* Per camera, `frames_per_camera` (default 2) depthless frames (OpenScene: the 10 Hz sweeps) whose time
   is 0.25–2.5 s before the window's first or after its last context frame; the side is drawn at random among the
   sides that have frames. They join the item's supervision frames.
2. *Render.* The chunk's prediction, made from its own context frames only, is rendered into those cameras: static
   layer and sky only, since the motion layer says nothing outside the window.
3. *Mask (INVALID, no loss).* The ego vehicle; annotated boxes moving faster than 0.5 m/s or of an always-moving
   class (projected, dilated); and pixels whose rendered point (opacity > 0.5, at the expected distance) no context
   frame observed (`observed_space_mask`). A point counts as observed if it projects into some context frame and lies
   on or in front of that frame's depth label (≤ label × 1.05 + 0.5 m), or the label there is sky. Floaters in
   observed free space are therefore supervised; surfaces the context never saw are not.
4. *Loss.* The normal render losses on the kept pixels: RGB MSE and LPIPS (masked pixels are replaced by the
   target, so they add nothing). Render-distance does not fire: the frames have no depth label. The gradient goes
   through the rasteriser to the Gaussians' positions, scales, opacities and colours, then into the decoder and
   the (unfrozen part of the) encoder.

**What it is expected to teach.** Photometric agreement from cameras 0.25–2.5 s away (about 3–25 m of baseline at
urban speed). Depth that is wrong but invisible from the context cameras shows up as parallax error there. So it
should teach correct depth indirectly, remove floaters and fix occlusion order in observed space, and stop
surfaces that are textured to look right only from the input views.

**What it did** (overfit10 frozen-4 A/B, step 1000, single seed; `PMT_FINETUNE.md` §4).
- E2 outside the window: +0.35 dB (train logs), +0.40 dB (val logs), on every log and in every bin.
- Targets inside the window gained +0.23 / +0.30 dB too, and the median rendered depth error matched the
  baseline to within 0.004 in every bin. The gain is mostly appearance (colour, sharpness, fewer floaters in front
  of surfaces), not geometry.
- Likely reasons: RGB is a weak depth signal on textureless road and sky, and MSE / LPIPS can also be reduced by
  blurring; 2 outside frames per camera against the inside supervision is a small share of the loss.
- The mask is computed from the *predicted* depth, so pushing a badly rendered surface behind the observed one
  removes it from the loss. The kept-pixel fraction (`train/outside_kept_frac`) stays flat over training
  (0.77, 0.82, 0.79, 0.80 per 250 steps), so the model does not learn to exploit that.

**Why it does not fix the merge.**
- It trains the right situation. In the merge, chunk *i+1*'s Gaussians are seen from chunk *i*'s cameras, which
  are 0–3.5 s before chunk *i+1*'s window: the "behind" case outside supervision trains. The cross-chunk fit in
  "Cause" (chunk *i+1* rendered into chunk *i*'s frames: 18.9 vs 22.6 dB) measures the same quantity.
- It is anchored to images, not to the other chunk. Two chunks agree only as far as each is right, and the
  residual depth error (±5–10 % at 10–40 m between neighbours) stays as disagreement. On the evidence above it does
  not move depth.
- It was already on. The checkpoint measured in this document (`pmt-openscene-motion-sweeps-lora-lr10-outside`,
  step 2216) was trained with it and still loses 3.5–3.9 dB in the merge. Expect gains of the order of its E2 gain
  (about 0.4 dB), not the 3–4 dB gap.

**Before building more.** A cheap check is whether outside supervision *can* move depth: more outside frames per
camera, a larger offset range, or LPIPS off on outside frames, judged by the E2 depth error, not only E2 PSNR.

The options below add what it lacks, a loss on agreement itself. They combine with it: images as the anchor,
agreement as the constraint, so that two chunks cannot agree on a wrong answer.

**Options**, cheapest first:
1. **Paired-window consistency loss.** Sample two overlapping or adjacent windows of the same log in one training
   item, reconstruct both, render each chunk's static layer into the other's frames, and penalise the depth (and
   colour) difference on pixels both observed. Doubles the reconstruction cost of an item.
2. **Shared-frame depth agreement.** With overlapping windows, the shared frames get a predicted distance from
   each window; penalise their disagreement directly on those pixels, no render needed.
3. **Longer context.** More frames per chunk means fewer chunks per log and fewer seams. Costs memory and
   departs from the T = 8 the fine-tunes trained with.

**Check.** The merge diagnostic and E2 on the same logs, against the same checkpoint trained without the loss
(one variable). Success: a smaller gap between single-chunk and merged PSNR, and no E2 regression.

**Limits.** Consistency can be reached by both chunks being wrong the same way; keep the depth and E2 numbers
against labels next to the consistency number. It does not fix colour (Direction A item 3).

## Direction C: a streaming model (render-to-condition)

A research direction, not a fix. **Not built.** Chunks disagree because each is reconstructed alone: chunk *i+1*
never sees what chunk *i* predicted. A streaming model conditions each chunk on the scene reconstructed so far, so
that agreement becomes something the network decides, not a hand-written merge rule. It also matches the
rendering-engine use, which builds and extends one scene as a log plays.

**Design.**
- After chunk *i*, render the accumulated static layer + sky into chunk *i+1*'s context cameras with the existing
  gsplat renderer: distance along each pixel's ray, RGB, and opacity. Poses are known and calibrated, so the prior
  is pixel-aligned with chunk *i+1*'s inputs and in the decoder's own unit (ray distance).
- Feed the maps to chunk *i+1* through a new input branch (extra channels at the patch embedding, or a per-patch
  prior token), zero-initialised so that at step 0 the model equals today's. Built only when a default-off config
  field is set, so the released weights still load with `strict=True`.
- Predict, besides distance, a per-pixel weight for trusting the prior (keep / correct / replace). Where the
  prior's opacity is low the model predicts from scratch, as now.
- Inference (`run_inference --stream`, not built): chunks in order, each conditioned on the scene so far; the
  merge becomes "append new Gaussians, suppress old ones where the new chunk did not trust the prior".

**Training.**
- Items hold 2–3 consecutive windows of one log (a default-off `PMTIndexDataset` field over the existing chunk
  sampler). Unroll them with gradients cut between chunks.
- Drop the prior at random, with a probability that decays over training, and lengthen the unroll by a curriculum.
  GaussianWorld (below) reports that training directly on long sequences failed without both.
- Losses: the existing ones on every chunk, outside supervision unchanged, optionally an agreement term between
  chunk *i+1*'s distance and the prior where both observed a pixel.
- Cost: 2–3× the reconstruction per item.

**Prior work** (literature check 2026-12-02 by the `scene-researcher` agent, through a summarising fetch tool, so
details are second-hand; "abs" = abstract only, "full" = full text).

| Method | State carried between steps | Data | Relevance |
| --- | --- | --- | --- |
| [LongSplat](https://arxiv.org/html/2507.16144v1) (full), 2025 | Gaussians rendered into the current view as a "Gaussian image", shallow CNN, soft update mask | DL3DV, poses given | Closest mechanism: render-to-condition with a keep/replace mask. Reports 21.02 vs 17.77 dB (DepthSplat) at 120 views |
| [ReCoSplat](https://arxiv.org/html/2603.09968) (full), 2026 | Accumulated scene rendered at each incoming pose, cross-attended with the observation, plus a pruned KV cache | not driving | Learned embedding when no scene exists yet; pruned the KV cache by about 93 % |
| [StreamSplat](https://arxiv.org/html/2608.01659) (full), 2026 | Cached geometry projected to depth / confidence anchors | ScanNet | Confidence-weighted anchors against bad early geometry persisting |
| [GaussianWorld](https://arxiv.org/html/2412.10373v1) (full), 2024 | Previous Gaussians ego-aligned and fed as input | nuScenes surround, occupancy | Driving precedent; history-dropout + length curriculum |
| [UniSplat](https://arxiv.org/html/2511.04595) (full), 2025 | Static Gaussian memory merged at output, cached scaffold features as input | Waymo, nuScenes | Driving, multi-camera; consistency reported qualitatively |
| [STORM](https://arxiv.org/html/2501.00602) (full), 2025 | none; clips merged | Waymo, AV2, nuScenes | Reports "artifacts ... in overlapping regions when merging clips": the same problem as ours |
| [CUT3R](https://arxiv.org/html/2501.12387) (full), [TTT3R](https://arxiv.org/abs/2509.26645) (abs), 2025 | Recurrent state tokens | mostly not driving, poses not given | Report drift beyond the training length; TTT3R gates state updates by confidence |
| [StreamVGGT](https://arxiv.org/abs/2507.11539), [Spann3R](https://arxiv.org/abs/2408.16061), [MUSt3R](https://arxiv.org/abs/2503.01661), [Point3R](https://arxiv.org/abs/2507.02863) (abs) | KV cache / feature memory / pointer memory | details unverified | The KV-cache alternative |

**What would be new.** The mechanism (render the accumulated scene into the next view and condition on it) is
published: LongSplat, ReCoSplat and StreamSplat. Not found in two searches, which is absence of evidence, not
proof:
- render-to-condition for calibrated multi-camera driving 3DGS;
- the prior expressed as distance along the same calibrated rays the head predicts;
- the prior combined with dynamic layers and per-camera ISP;
- cross-chunk agreement as a stated objective with a metric. The papers above report it qualitatively or not at all.

Not checked: StreamGS, [MCSplat](https://arxiv.org/pdf/2610.25345), [Freeforward4d](https://arxiv.org/pdf/2611.24007).
Check these before claiming novelty.

**Why render-to-condition over a KV cache.** The prior is in the output's own unit and pixel-aligned, so the
network can compare it with what it would predict; it can be inspected as an image; it has three direct
precedents. A KV cache over 64 images per chunk is heavy (ReCoSplat pruned 93 %) and nothing in it forces metric
agreement.

**Risks.**
- **Drift past the training length** (CUT3R, TTT3R). Train with a length curriculum; evaluate on whole logs.
- **Consistent but wrong.** Chunk 0's ~5 % depth error becomes the anchor for the whole log. Keep the error
  against labels next to every consistency number.
- **A weak prior where it matters.** For forward cameras, the prior covers what the previous chunk saw at long
  range, where its depth is worst. The trust weight has to learn to discard it.
- **The fault may be a per-chunk scale.** Checked 2026-12-02 on one log: it is not. No per-chunk scale or rigid
  correction recovers held-out PSNR ("Cause" above), so a cheap global fix is ruled out there. Direction B option 2
  (a pairwise loss) remains the cheaper alternative to compare against.

**Evaluation.** The literature has no cross-window consistency metric to adopt, so keep this repo's and add
length scaling:
1. The single-chunk vs merged colour-fitted PSNR gap on the same frames (the diagnostic above), on at least three
   logs and more than CAM_F0.
2. Neighbour-chunk depth ratio on overlaps: median and spread per chunk pair.
3. PSNR and depth error against chunk index over a whole log, to expose drift.
4. Depth vs MoGe-3 labels and E2, to catch consistent-but-wrong.
5. The same checkpoint with the prior dropped, to confirm single-chunk quality has not regressed.

**Experiment that would settle it.** On the overfit10 setup, three arms from the same init and seed:
baseline, shared-frame depth agreement (Direction B option 2), render-to-condition. Evaluate with items 1–5,
single seed stated.

## Order

0. **The Gaussian FM plan** (Step 0 above) comes first; these directions feed its G-08 merge and E-cmp readout.
1. **Direction A items 2 and 3** (ownership by observation quality, per-camera colour): no training, every
   checkpoint. Item 1 (per-chunk alignment) is ruled out on the one log measured, and so are chunk overlap
   (`--chunk-overlap-frames 4`, 2026-12-02) and longer chunks at inference (`--n-frames 18`, 2026-12-03).
2. **Directions B and C are the main path.** The disagreement is per surface and grows with range, so only
   predictions that agree remove it: a pairwise consistency loss (B) first, the streaming model (C) as the research
   step if B leaves a gap.

For the rendering engine, rendering from the chunk nearest the novel camera, instead of one merged scene, avoids
the merge altogether at the cost of seams between chunks; it is not part of any direction.
