# F6: anchor-query feed-forward surfels for CGV-Map (RoadSplat-style)

Status: proposed 2026-12-16, not run. Written 2026-12-18.
Plan doc (F6 under Phase 1): https://claude.ai/artifact/DmQYEkVGK5UXeynwBxZ6dd
Results log: Notion FF-CGV, https://app.notion.com/p/juyebshin/FF-CGV-41e602c48d9a8000bc88e641f86f54c1 (page ID 41e602c4-8d9a-8000-bc88-e641f86f54c1). Log F6 results there under a new toggle "F6 anchor-query FF surfels".

## 1. Goal

A feed-forward network predicts CGV-Map's per-surfel attributes directly on the same uniform meshgrid that per-scene CGV-Map optimizes. Each anchor of the lattice is a query over surround-view image features. The output is a surfel set in CGV-Map's own format, so vectorization, refinement, F (far LiDAR clip) and S05 run on it unchanged.

F6 is a concrete design for Phase 2's option A (optimization-aware FF initializer), which is otherwise off.

The contribution has to be label quality from a prior learned across logs, not speed:

- D1: the default init already reaches converged mAP at 5% of the iterations (45.0 ± 1.2 at 5% vs 44.7 ± 2.7 converged).
- Gaussian optimization is about 48% of the per-log cost, so removing it entirely caps the end-to-end speedup near 1.9×.
- Stopping at 5% already cuts optimization about 20× (about 394 s to 20 s per log at cr15) without any FF model.

## 2. RoadSplat: the template

[RoadSplat](https://doi.org/10.48550/arXiv.2612.10383) (Huang et al., arXiv 2612.10383 v1, 2026-12-07; code not released) is RoGS's meshgrid-surfel representation made feed-forward. It is evaluated on nuScenes only.

The details below came from a fetch tool's account of the paper's full text, not the text itself. Check every exact number against the PDF before building on it.

### 2.1 Method, as reported

| Component | RoadSplat |
| --- | --- |
| Inputs at inference | Multi-view or sequential images, 2 Hz (40 frames per 20 s clip). Poses and trajectory given. No LiDAR. |
| Grid | Trajectory projected onto the XY plane, region partitioned into a uniform grid at 0.05 m per anchor. Extent around the trajectory not stated. |
| Anchor height | Fixed camera-to-ground height prior z₀ (value not stated). |
| Primitive | Surfel-like (cites 2DGS). Vertical scale fixed at 0.01. |
| Horizontal scale | s_i = clamp(s₀ + ω·softplus(ŝ_i), s_min, s_max), s_min = 0.01, s_max = 0.4, ω learnable, s₀ not stated. |
| Rotation | Yaw only, quaternion [cos θ/2, 0, 0, sin θ/2]. |
| Backbone | VGGT (DINO-pretrained ViT with alternating attention) plus a DPT head giving perspective-view features and a depth prior. Benchmark resolution 518×280. |
| Lifting: coarse | Height-adaptive pillar sampling: K = 11 points per anchor in [−H_max, H_max] (±0.4 m in the full model). An MLP takes each sampled feature and its relative height; a softmax over the K samples gives weights for a weighted sum. |
| Lifting: fine | Refined 3D points are reprojected into the valid views and bilinearly sampled. A softmax over views (MLP_sp) fuses them. How the refined coordinates are computed is not stated. |
| Temporal fusion | Recurrent, per-channel gate: f = β⊙f_curr + (1−β)⊙f_prev, β = sigmoid(MLP_gate([f_curr ‖ f_prev])). Frame order and iteration count not stated. |
| Heads | Gaussian head (scales, yaw, colour, opacity), semantic head (N classes, e.g. road and lane markings), height head (bounded ΔZ; parameterization not stated). |
| Losses | L = 1.0·L_RGB + 0.1·L_Depth + 0.05·L_Sem. L_RGB: masked squared L2 + 0.1·LPIPS. L_Depth: scale-invariant, per-mask normalized, against a dense prior D* (source not stated). L_Sem: cross-entropy, class 0 ignored. Supervision mask: semantic road prior ∩ rendered opacity > 0.05. |
| Semantic targets | Mask2Former (Swin-L) pseudo-labels. |
| Rendering | 3DGS rasterizer onto the target perspective views. |
| Long sequences | One forward pass over 40 frames; no chunking, tiling or merging described. Memory not reported. |
| Training | 30,000 iterations, batch 16, 16 GPUs, about 40 h. nuScenes 700 train / 150 val scenes. Optimizer and learning rate not stated. |

### 2.2 Results, as reported (10 nuScenes val scenes)

| Method | Input Hz | Epochs | Time (s) | PSNR | mIoU |
| --- | --- | --- | --- | --- | --- |
| RoGS | 2 | 2 | 8.61 | 17.61 | 0.56 |
| RoGS | 12 | 2 | 22.61 | 21.78 | 0.55 |
| RoadSplat | 2 | – | 9.36 | 22.25 | 0.56 |

| Ablation | PSNR | mIoU |
| --- | --- | --- |
| Full (11 points, ±0.4 m) | 22.25 | 0.56 |
| w/o depth supervision | 21.87 | 0.55 |
| w/o temporal fusion | 19.19 | 0.51 |
| w/o pillar sampling | 22.00 | 0.55 |
| 1 point, ±0.4 m | 21.29 | 0.55 |
| 11 points, ±0.2 m | 22.00 | 0.55 |
| 21 points, ±0.2 m | 21.96 | 0.55 |

What this supports and what it does not:

- Temporal fusion is the component that matters most; pillar sampling and depth supervision add little.
- Semantics are no better than per-scene RoGS (mIoU 0.56 vs 0.56), and RoadSplat is slower than RoGS at the same 2 Hz input.
- No height error, no Chamfer distance, 10 scenes only.

### 2.3 Unstated or inconsistent

- Not stated: camera set (surround view is listed as future work, so likely not surround), whether VGGT is frozen and which checkpoint, grid extent, z₀, s₀, feature channels, depth target D*, class list, colour and opacity activations, temporal iteration count and frame order, optimizer and learning rate.
- Pillar range: the text discusses ±0.2 m, Table IIb lists ±0.4 m for the full model.
- The text mentions a 12-epoch RoGS configuration that is not in Table I, and says the 12 Hz run had an extended budget while the table lists 2 epochs.
- The conclusion says "orders of magnitude faster" than optimization; the measured speedup over 12 Hz RoGS is about 2.4×.

## 3. F6 design

### 3.1 Anchors

- CGV-Map's own lattice over the cr25 corridor, generated by the same code as the per-scene run. xy is byte-identical to the per-scene surfels.
- z prior: the height of the nearest static LiDAR road point N(i), computed on the full road cloud, as in the default per-scene setup.
- Keep each anchor's N(i) distance as an input feature and for the evaluation breakdown.
- Scale: logs hold millions of anchors (val_002: 9.6M surfels at cr15, 48.6M road points).

### 3.2 Backbone

- The F0-tuned Instant NuRec image encoder (updated geo model `pmt-geo-av2-nusc-waymo-lora-lr10-outside-4ep`) used only as a multi-view feature extractor.
- Geometry comes from the anchor position and the calibrated projection, not from NuRec's predicted depth. NuRec's scale drift and its nuScenes height bias (+0.12 m at 10–20 m, 4 of 99 scenes above 0.5 m, measured in F0 on the earlier `pmt-geo-av2-nusc-waymo-2ep` model) therefore do not enter.
- NuRec's semantic head is not used (the earlier geo model's head had only the 5 released classes, with no lane, crosswalk or boundary).

### 3.3 Surround-view lifting and fusion

- Project each anchor into every ring camera and frame that sees it: 7 ring cameras on AV2, 6 cameras on nuScenes. F0 ran at 2 Hz with 7 cameras and 8-frame windows; start from the same frame rate.
- Pillar sampling as in RoadSplat (K = 11, ±0.4 m), centred on the z prior. Widen the range where N(i) is far; the threshold and range are open.
- Fuse cameras with a softmax over views (RoadSplat's fine stage).
- Temporal fusion: RoadSplat's gated recurrent update over frames, extended across traversals of the same multi-trip group.

### 3.4 Heads and parameterization

Per anchor, the attribute set the per-scene surfels carry:

| Head | Output | Proposed parameterization |
| --- | --- | --- |
| Height | Δz | H·tanh(·), H = pillar half-range |
| Position | Δxy | (s/2)·tanh(·), s = lattice spacing |
| Colour | RGB | sigmoid (our choice; RoadSplat does not say) |
| Opacity | α | sigmoid (our choice) |
| Scale, rotation | as per-scene | Predict only what the per-scene config optimizes; keep fixed what it keeps fixed (check the cr25fc RoGS config). |
| Semantics | CGV-Map class logits | same class set as the per-scene label render |
| Feature | 13-d DINOv3 latent | regression |

Δxy: the bound keeps anchors from crossing neighbours or opening gaps. Per-scene CGV-Map runs with opt_xy false and its N(i) supervision assumes fixed xy, so Δxy = 0 is an ablation arm. Expect gains, if any, only at curbs and marking edges.

### 3.5 Supervision

Two terms, usable together:

1. **Distillation:** per-anchor regression and classification toward converged per-scene CGV-Map surfels on the training logs. The lattice is identical, so targets are one-to-one. On its own this caps the model at its teacher.
2. **CGV-Map's own losses:** LiDAR BEV height and label targets on N(i), plus the Mask2Former semantic, RGB and DINOv3 terms on rendered surround views, with the per-scene renderer and the same terms and weights as the cr25fc config. Only this term can beat the teacher in LiDAR holes and beyond the cr7 corridor.

HD-map GT is for evaluation only: never train on it or tune thresholds on it.

Teacher scenes: the existing RA-L train-split scenes are cr7 (692 logs, official train split). cr25 teachers on the F6 training logs have to be produced, or the distillation term is restricted to the cr7 corridor while term 2 covers the rest. Decide before Stage 2.

### 3.6 Long logs

- Tile along the trajectory. Each anchor attends only to frames whose camera sees it within a distance limit (visibility list from projection).
- Stitch tiles by anchor index; overlapping tiles average or take the tile whose centre is nearest.
- RoadSplat reports neither memory nor tiling, so tile size is set by Stage 1.

### 3.7 Splits

- Train on AV2 logs outside the 150 geo-val logs. Evaluate on the 61 dev logs (6 multi-trip groups, all geo val), then the full 150.
- Downstream training needs labels on train logs. Cross-fit: k folds over the training logs, each fold labelled by a model that never trained on it.

## 4. Build plan

Each stage ends with its check passing and its result logged to FF-CGV. New code paths are default-off config keys, and the per-scene baseline path stays unchanged.

1. **Stage 0, data interface.** Per log: lattice anchors (xy, z prior, N(i) distance), cameras (intrinsics, extrinsics, poses per frame), visibility lists per tile, and teacher attributes from converged scenes. Check: anchor xy byte-identical to the per-scene lattice; z prior equal to the per-scene height target.
2. **Stage 1, overfit one log.** Distillation only, on one training log. Check: predicted attributes reproduce the teacher, and its vectorized labels match the teacher's labels. Measure memory and step time per tile.
3. **Stage 2, train.** Distillation plus CGV-Map losses on the training logs.
4. **Stage 3, dev evaluation.** The arms in §5, 3 seeds each.
5. **Stage 4, only if Stage 3 passes.** All 150 AV2 logs and nuScenes; cross-fit train-split labels for downstream training; optionally ForeSplat's MetaGrad rule so the output is a good start for refinement (Phase 2 option A).

## 5. Evaluation

Setup: 61 dev logs, cr25, 3 seeds per arm, scored plain and with S05. Default labels are cr25 full cloud + F.

| Arm | What it is |
| --- | --- |
| (1) Per-scene CGV-Map | cr25 full cloud + F. The cr25fc runs (`RoGS/output/cr25fc_s{17,18,19}`) already cover the dev logs; score them on the dev subset. |
| (2) F6 alone | F6 surfels, vectorized with no optimization |
| (3) F6 init + 5% | F6 surfels plus 5% of the per-scene iterations |
| (4) (3) with Δxy = 0 | Δxy ablation |

- **Pass:** (3) beats (1) beyond the 3-seed spread on chamfer AP (Welch t ≥ 2), or (2) matches (1) within the spread. Speed alone does not pass.
- **Breakdown:** inside vs outside the cr7 corridor, and cells with vs without nearby LiDAR. D3 found the error beyond LiDAR is mostly false road and false boundary (92% of predicted boundary blocks more than 1 m from LiDAR are false), so a gain must show there.
- **Scoring:** unmasked chamfer AP at 60 × 30 m (0.5 / 1.0 / 1.5 m), plus C-mAP and mGAP. Masked scores are not comparable across arms with different masks. Secondary: 100 × 50 m chamfer AP at 1.0 / 1.5 / 2.0 m, the protocol run on 2026-12-14.
- **Matching configs:** the cr25fc runs use the fixed camera hood masks (no `legacy_camera_names`). Arms (3) and (4) must use the same.

## 6. Prior evidence and risks

Earlier FF results argue against easy gains:

- F2 (FF init) was dropped at G1: the speed track failed.
- F3 fill lowered boundary to 47.5 ± 0.4 against full cloud's 50.5 ± 1.0 (−3.0); F3-off lowered it by 4.4.
- FF semantics were worse than the Mask2Former vote in LiDAR holes: 39.9% of FF road fill inside the drivable area vs 51.2% for the vote, and 11.7% of FF off-road inside it vs 6.0%.
- D8(b): camera observation count does not separate true from false far-field pieces (AUROC 0.38–0.59); LiDAR distance does (boundary 0.82 / 0.89).
- Much of the "road" in LiDAR holes is probably paved surface the AV2 drivable area leaves out (parking lots, driveways), which no label source separates from road.

What F6 adds over those is a model trained across logs on CGV-Map's own lattice and targets. Two further risks:

- Distillation alone reproduces the teacher's errors; the gain must come from the CGV-Map loss term and cross-log learning.
- RoadSplat's own evidence is thin (§2.2): its semantics did not beat per-scene RoGS.

## 7. Open decisions

- Run in parallel with D8(f), or after it.
- Freeze the NuRec encoder, or fine-tune it.
- cr25 teacher scenes on the training logs, or distillation within the cr7 corridor only.
- Pillar range where N(i) is far.
- Δxy on or off by default.
- k for cross-fitting.

## References

- [Huang 2026, RoadSplat](https://doi.org/10.48550/arXiv.2612.10383): template for F6.
- [Feng 2024, RoGS](https://doi.org/10.48550/arXiv.2405.14342) (not read in full): the meshgrid-surfel representation CGV-Map builds on.
- [Instant NuRec](https://arxiv.org/abs/2607.14203) (not read in full): F6's feature backbone (F0-tuned).
- [ForeSplat](https://arxiv.org/abs/2605.22020) (not read in full): MetaGrad rule for optimization-aware initializers (Stage 4 option).

Coverage: RoadSplat's methods and numbers came to me as a fetch tool's account of its full text, not the text itself, so check an exact number against the paper before you reuse it. The other references were not read for this file.
