# Instant NuRec architecture: one forward pass, module by module

This doc follows one batch from the dataset to the loss, or to the exported primitive. For each step it names the
file and line to read. It covers the training composition (`KelvinInstantNuRec`, the path used for fine-tuning) and
then the differences in the inference composition (`KelvinStaticCore`).

**Line numbers** are for the working tree on 2026-11-27: HEAD `435b2c9`, plus the uncommitted cross-window and
encoder-tuning changes in `kelvin.py`, `system.py`, `renderer.py`, `pmt_index.py` and `config_schema/`. They drift
as the code changes, so search for the quoted symbol when a line no longer matches.

**Shapes** below assume the OpenScene configs:
- 8 cameras × T = 8 context frames, so V = 64 images per item, at 504 × 280.
- Patch size 14, so a 20 × 36 token grid per image.
- `B` = items per GPU. `V` = images per item (cameras × frames, ordered camera by camera).
- `scene_rescale` = 0.15.

## 0. The pass at a glance

```
PMTIndexDataset.getitem_allow_exceptions        context frames, supervision frames, cuboid tracks (CPU)
  └─ InstantNuRecDataBatch.maybe_compute_rendering_data   world rays (B,V,H,W,6), ray timestamps, poses
TrainingSystem.forward_losses
  ├─ KelvinInstantNuRec.prepare_context          normals from depth labels (labels only)
  ├─ KelvinInstantNuRec.reconstruct_with_supervision
  │    ├─ KelvinDAv3Encoder.encode               patch embed + camera token + 12-block alternating-attention ViT
  │    │                                         -> 4 feature maps (B,V,20,36,1536)
  │    ├─ KelvinDPTDecoder.decode                depth / context (rgb, normal, semantics) / motion / Gaussian heads
  │    │                                         -> one Gaussian per pixel, split into static and dynamic layers
  │    ├─ CubemapDecoderSky.decode               learned sky cubemap (B,6,448,448,3)
  │    └─ PerCameraAffinePostProcessing          one 3x4 colour affine per camera
  │    -> KelvinInstantNuRecPrimitive (per item) + SupervisionPack (dense per-pixel predictions)
  ├─ render_supervision (gsplat 3DGUT)           supervision frames: Gaussians + sky composite + affine
  └─ TrainingLosses                              context losses on the SupervisionPack + render losses
training_step: manual_backward, optimizer.step, cosine-with-warmup scheduler
```

## 1. Data: from an index log to a batch

| Step | Where | What happens |
|---|---|---|
| Sample a training item | `instant_nurec/datasets/pmt_index.py:527` `getitem_allow_exceptions` | Draws context frames (`_sample_context` :242) and independent supervision frames (`_sample_supervision` :282). Optionally adds cross-window frames (`_sample_outside` :299). |
| World frame | `pmt_index.py:537-540` | `T_world_ref` = inverse of the first camera's pose at its first context frame. Everything downstream is in this frame. |
| Per-frame tensors | `pmt_index.py:411` `_build`, `_load_labels` :371 | RGB, ray-distance depth (`z_to_ray_distance` :88), semantic class, `RayFlags`, the pinhole intrinsics after `CameraSubsampler`, and the rig trajectory. |
| Cuboid tracks | `pmt_index.py:500` `_cuboid_tracks` | Annotated boxes over the context span, used for motion (step 3c). |
| Retry on failure | `datasets/instantnurec_base.py:161` `__getitem__` | A failed item is replaced, up to 10 times. |
| Loader, resumable sampler | `training/data.py:25` `SkipBatchSampler`, :134 `_make_dataset` | |
| Rays | `utils/batch.py:793` `maybe_compute_rendering_data` → `CameraFreePoseViewGeometry._to_rendering_data_single_batch` `utils/batch.py:648` | For each frame: world-space rays `(H,W,6)` = origin + unit direction (rolling-shutter aware, start/end pose), per-ray timestamps, `poses_tquat_startend` and the sensor model. Called at the start of `forward_losses` (`training/system.py:310`). |
| depth ↔ distance | `utils/batch.py:126` `distance_to_depth_scale` | The z component of each unit camera ray. Network depth is camera z, and `distance = depth / scale`. |

## 2. Context preparation

`KelvinInstantNuRec.prepare_context` (`model/kelvin.py:78`) fills in missing normal labels. It back-projects the
depth labels, takes the cross product of the central differences, and sets `VALID_NORMAL`. It touches labels
only, not the network.

`_grab_metainfo` (`kelvin.py:113`) collects `camera_idxs` (B,V), which group images by camera for the affine
(step 5). It also builds a `TimeRemapping` per item, which gives the frame gaps for motion.

## 3. Encoder: `KelvinDAv3Encoder.encode` (`model/backbone/encoders.py:109`)

The structure is Depth Anything 3's backbone: one DINOv2-style ViT-B/14 whose later blocks alternate between
per-image and cross-view attention. There is no separate "DINOv2 then aggregator" split like VGGT's. The weights
come from DA3's `model.backbone.pretrained.*` and `model.cam_enc.*` (`model/blocks/dav3.py:30`, key mapping).

| Step | Where | Detail |
|---|---|---|
| Camera token input | `encoders.py:124-141` | c2w at the **end-of-frame** pose, translation × 0.15. FoV (w, h) is taken from a pinhole approximation of each sensor (`_fov_wh_from_pinhole` :100). |
| Image tokens | `encoders.py:148` | ImageNet normalisation, then `PatchEmbed` (a 14 × 14 conv, 3 → 768) gives (B,V,20,36,768). Per-image only. |
| Camera encoder | `encoders.py:154` → `model/blocks/dav3.py:186` `CameraEncoder.forward` | [t (3), quaternion (4), fov_h, fov_w] = 9 dims → MLP → norm → trunk → norm, giving one 768-d token per image. **This is the only path by which pose and intrinsics enter the network.** |
| ViT forward | `encoders.py:157` → `model/blocks/aa_vit.py:181` `get_intermediate_features` | Runs under autocast (bf16-mixed in training). |

Inside `get_intermediate_features` (`aa_vit.py`):
1. **Tokens** (:210): [CLS + pos] + (patch tokens + position embedding interpolated from 37 × 37, :116), giving (B,V,1+720,768).
2. **Blocks 0–3** (:230): per-image self-attention over each image's own tokens. No RoPE, no qk-norm.
3. **At block 4** (:237-249): the CLS token is replaced by the camera token. From here on, the camera token is the
   CLS token, so pose and FoV condition everything after block 4.
4. **Odd blocks 5, 7, 9, 11** (:252): global attention over all V × 721 tokens of an item, i.e. cross-view.
   RoPE positions come from `get_rope_positions` (:140): every image token gets the **same** global position, and
   only the CLS tokens differ. So cross-view attention carries no relative 2D position between patches; position
   comes only from the absolute position embedding added at step 1.
5. **Even blocks 4, 6, 8, 10** (:258): per-image attention with 2D RoPE (row, col). Blocks ≥ 4 use qk-norm (:105).
6. **Outputs** (:265): after blocks 5, 7, 9 and 11 (`take_block_indices`), the image features are
   `cat[local_x (the last per-image block's output), LayerNorm(x)]`, giving **(B,V,20,36,1536)**. The CLS
   features are `cat[local, global]` (B,V,1,1536). The decoder config's `embed_dim: 1536` is this concatenation.

Attention block: `model/blocks/attention.py:326` (`x + ls1(attn(norm1 x))`, then the MLP). Self-attention is
`:68`: qkv Linear → q/k norm → RoPE → `scaled_dot_product_attention` → proj.

Output: `KelvinMultiscaleFeaturesLatent(features=[4 × (B,V,20,36,1536)], cls_tokens=[...])`
(`model/backbone/base.py:49`). `.deepest` is the block-11 map.

## 4. Decoder: `KelvinDPTDecoder.decode` (`model/backbone/decoders.py:299`)

Every head except the motion head is a **DPT head** (`model/blocks/dpt.py:278` `DPTFullHead`), with the same
structure:
- `DPTReassembleBlock` (:31, forward :83): for each of the 4 feature maps, LayerNorm, then a 1 × 1 conv to
  [96, 192, 384, 768] channels, then resize ×4, ×2, ×1, ×½ (80×144, 40×72, 20×36, 10×18 tokens), then a 3 × 3 conv
  to 128 channels.
- `DPTFusionHead` (:153, forward :229): refines from coarse to fine (`DPTFusionBlock` :109), applies a conv,
  bilinearly resizes to the full 280 × 504, optionally adds full-resolution RGB features, adds a position
  embedding, and applies a 2-layer conv to the output channels.
- The heads run in chunks of 4 images (`dpt_chunk_size`) with gradient checkpointing (`dpt.py:331`).

Order of work in `decode`:

| Step | Line | Output |
|---|---|---|
| a. Depth head | `decoders.py:321-324` | 2 channels: `pred_depth = exp(raw) / 0.15` (**camera-z depth, metres**) and a confidence `exp(raw) + 1`. No loss reads the confidence. |
| b. RGB fusion | `:326-331` | 3 convs on the full-resolution input RGB → 64-channel features. They're added only into the context head. |
| c. Context head | `:332-346` | 3 + 3 + n_classes channels: **RGB** (`sigmoid(2x)`), **world normal** (normalised) and **semantic logits** (5 classes: OTHERS, EGO, SKY, ROAD, MOVABLE, `primitives/kelvin_primitive.py:42`). This RGB is also the Gaussians' colour. |
| d. Motion | `:347-375`; head at `:94` (`TimeModulatedMotionHead`, forward `:168`) | Per pixel, the 3D flow to the previous and next frame times (± frame gap), divided by 0.15. |
| e. Track override | `:377-419` | If cuboid tracks are given: lift pixels with the *detached* predicted depth, associate them with **dynamic** tracks, and replace the dynamic mask and flows with box-warped ones. The learned flows are kept for the velocity loss. |
| f. Gaussian head | `:422-442` | 8 channels: scale (3), quaternion (4), opacity (1). Activations below. |
| g. Assemble | `:449-525` | Splits pixels into static and dynamic layers and builds the `SupervisionPack`. |

**Motion head detail.**
- It reads only the global half of each feature map (`feat[..., 768:]`, `:213`).
- Its CLS tokens are [camera CLS (global half), source-time embedding] (`:215`).
- It runs one modulated attention block conditioned on the prev/next target-time embeddings (`:216`). That block
  is `motion_depth: 1` with `aa_start_block_idx=0`; block 0 is even, so it is **per-image**. The motion head
  itself has no cross-view attention.
- The same block runs on each of the 4 levels, then a DPT head (`final_motion_head`, `:220`) outputs 6 channels.
- Dynamic mask: argmax == MOVABLE (`:357`), or the track association when tracks are given.

**Gaussian parameters.** Activations are in `model/activations.py`:
- **Position** (`:438`): `ray_origin + ray_dir × (pred_depth / distance_to_depth_scale)`. Geometry is predicted
  only as distance along calibrated rays.
- **Scale** (`activations.py:56`): `exp(x + log 0.045 − 2.9)`, clamped to [`scale_min`, 0.045], then ÷ 0.15.
- **Rotation**: L2-normalised quaternion, in world space.
- **Opacity** (`activations.py:36`): `sigmoid(x − 2)` × a hard mask `(1 − p_EGO − p_SKY) > 0.5`, which is
  **detached** (`decoders.py:433-436`). Sky and ego pixels get zero opacity, and that mask gets no gradient
  through opacity.
- **Colour**: the context head's RGB (step c). There is no separate colour head and no spherical harmonics.

**Layers** (`decoders.py:467-500`; classes in `primitives/kelvin_primitive.py`):
- `KelvinStaticLayer` (:124): every non-dynamic pixel's Gaussian, plus its semantic argmax and normal.
- `KelvinDynamicLayer` (:268): 3 keyframes per Gaussian (prev, now, next positions and timestamps). Density is
  clamped to ≥ 0.75 (`ensure_minimum_density`, :330).
- `SupervisionPack` (`model/supervision.py:22`): dense per-pixel depth, RGB, normal, logits and motion, for the
  context losses.

## 5. Sky and per-camera colour affine

**Sky, training model** (`model/backbone/sky.py:168` `CubemapDecoderSky.decode`):
- The keys and values are the deepest features (1536 → 384, `:195`), plus an RGB patch embedding, plus an
  embedding of the ray-direction patches.
- The queries are ray embeddings of the cubemap texels (6 faces × 32 × 32 patches, `:200`) plus a learned token.
- One cross-attention block (`:204`), then a DPT upsampler to 448 × 448 per face, clamped to [0, 1] (`:214`).
- Output (B,6,448,448,3). The released `.pth` has **no** `sky.*` weights; see step 9.

**Affine** (`model/post_processing.py:57`, decode :97; called from `kelvin.py:138`):
- One learned token per camera cross-attends over the block-11 features of all of that camera's context frames.
- A linear layer gives M = I + Δ (3 × 3) and b (3).
- The linear layer is zero-initialised, and its gradient is detached until
  `post_processing.optimization_start_global_step` (`kelvin.py:210`, `post_processing.py:119`).
- Applied only in rendering, after the sky composite (step 6).

The primitive is assembled in `kelvin.py:157` `_build_primitives`: a `KelvinInstantNuRecPrimitive`
(`primitives/kelvin_primitive.py:423`) of static layer, dynamic layers, sky cubemap and affine (n_cameras,3,4).

## 6. Rendering supervision frames (training): `training/renderer.py`

`render_supervision` (:172) renders each supervision frame under gradient checkpointing (:183) through
`_render_supervision_frame` (:98):
1. **Gather Gaussians** (`_gather_gaussians` :37): the static layer plus each dynamic layer interpolated to the
   frame's mid-exposure time. Interpolation is piecewise-linear with a density fall-off past the end keyframes
   (`KelvinDynamicLayer.interpolate`, `kelvin_primitive.py:370`). With `static_only` (cross-window frames), the
   dynamic layers are left out.
2. **Camera** (`_camera_kwargs` :56): pinhole, fisheye or f-theta, with distortion and rolling shutter.
3. **Rasterise** (:121): gsplat `rasterization` with `with_ut=True` (3DGUT), calibrated world rays,
   `render_mode="RGB-d"`, and the start/end view matrices for rolling shutter. Output: RGB, opacity-weighted
   distance, and alpha.
4. **Sky composite** (:156-161): `rgb = fg + (1 − α) · sky(ray dir)`. The sky gets gradient only on pixels labelled
   SKY; elsewhere a detached copy is used.
5. **Affine** (:167-168): `rgb' = M · rgb + b` for that frame's camera (`unique_sensor_idx`), then clamp.

Output: `RenderOutput(rgb, opacity, distance, sky_rgb)` (:30).

## 7. Losses: `training/losses.py`, called at `training/system.py:350`

The total loss is the weighted sum of the active terms (`losses.py:325`), averaged over items, not summed
(`system.py:357`). Weights below are from the OpenScene configs. A weight of 0 turns a term off.

| Term | Weight | Line | On | Target |
|---|---|---|---|---|
| `primitive_rgb` | 0.1 | :115 | context RGB (step 4c) | input image, L1 |
| `primitive_distance` | 1.0 | :129 | depth ÷ scale = distance | MoGe-3 ray-distance label, mean of the lowest 98% of \|err\| |
| `primitive_distance_gradient` | 1.0 | :151 | the same residual at strides 1, 2, 4, 8 | finite differences of the residual |
| `primitive_semantics` | 0.1 | :166 | logits | `semantic_class` / flag-derived target (`_semantic_targets` :64); 255 is ignored |
| `primitive_normal` | 0.2 | :179 | world normal | normals from depth labels (step 2), 1 − cos |
| `primitive_velocity` | 1.0 | :194 | learned flow | box-warped flow (`system.py:247` `_prepare_motion_reference`); vehicles weighted 1, others 0.1 |
| `primitive_sky_cubemap` | 0.01 | :217 | learned cubemap | supervision sky pixels unprojected into the cubemap (`system.py:229`); unobserved texels use the blurred prediction |
| `rgb` | 1.0 | :256 | rendered RGB | supervision image, MSE on `RGB_LABEL` & ¬`INVALID` |
| `lpips` | 0.2 | :269 | rendered RGB | VGG-LPIPS; invalid pixels are copied from the target |
| `distance` | 0.1 | :284 | rendered distance ÷ opacity | inverse-distance squared error |
| `background` | 2.0 | :305 | rendered opacity | 1 − SKY mask (only where semantics are valid) |

`TrainingSystem.forward_losses` (`system.py:309`) also:
- logs `train/psnr` on rendered pixels (`_render_psnr_inputs` :276);
- handles the cross-window frames (`invalidate_unobserved`, :336).

## 8. Optimisation step: `training/system.py:372` `training_step`

- Manual optimisation: `zero_grad`, then `forward_losses`, then `manual_backward` (:381), then `optimizer.step`.
  Errors are broadcast across ranks (`BroadcastExceptions` :41), so DDP does not deadlock on a single failing rank.
- One optimiser over all parameters with `requires_grad` (`configure_optimizers` :85; `training/optim.py`).
- A cosine-with-warmup schedule driven by epoch progress (:385-393).
- `on_train_batch_start` (:224) sets the affine-detach flag for the current step.
- Weight init: `initialize_weights` (:174). From `init_weights_paths.full` with `init_full_keep_heads`, the
  released weights load non-strictly.
- Entry point: `instant-nurec-train` → `training/run.py:231` `main` → `run_training` :178 (Lightning `Trainer`;
  checkpoints via `_StepCheckpoint` :123).

**What trains** (`kelvin.py:68-76`). By default everything trains: encoder, decoder, sky and affine.
- `freeze_encoder` freezes the whole encoder.
- `encoder_frozen_blocks` / `encoder_lora` (`model/encoder_tuning.py`) freeze the stem and the first N blocks, and
  put LoRA on the rest. Checkpoints then hold merged weights.

## 9. Inference composition (what differs)

| | Training (`KelvinInstantNuRec`) | Inference (`KelvinStaticCore`, `model/static_core.py:65`) |
|---|---|---|
| Entry | `system.py:317` | `model/__init__.py:155` `make` → `KelvinInferenceModel.reconstruct` (`model/inference.py:274`) → `static_core(...)` (:287) |
| Inputs | batches; reads rays and poses itself | pre-stacked tensors from `_extract_tensors` (`inference.py:119`); B = 1 per chunk |
| Encoder | `encode` (autocast, bf16-mixed) | same modules, inlined (`static_core.py:118-131`), **fp16** autocast (bf16 for point-query) |
| Heads | depth, context, motion, Gaussian | depth, context, Gaussian (:145-210). Motion runs only with `--include-dynamic --motion-source learned` (`inference.py:150`, `:228`) |
| Sky | learned `CubemapDecoderSky` | **observed** cubemap: the context RGB of SKY-argmax pixels splatted along their rays (`build_observed_sky_cubemap_with_mask`, :171). Released weights have no `sky.*` |
| Opacity mask | `KelvinSemanticClass.opacity_mask_from_semantic_probs` | the same formula with hard-coded indices (:205-210) |
| Static / dynamic split | argmax MOVABLE or tracks, inside `decode` | `_compute_motion` (`inference.py:150`), then the layers (:302-326) |
| Weights | `.ckpt` `state_dict` (`model.` prefix) | released `.pth` strict, or a `.ckpt` filtered to known keys, strict (`model/__init__.py:175-196`) |

After `reconstruct`, `GaussiansInstantNuRecSystem.predict_step` (`model/system.py:78`):
- runs chunk by chunk;
- applies `preprocess_for_export` (`kelvin_primitive.py:480`);
- optionally merges chunks (`predict/primitive_merge.py`: rigid alignment, affine reconciliation and
  `KelvinStaticLayer.voxelize`, `kelvin_primitive.py:205`);
- exports the PLY, sky and dynamic files (`on_predict_batch_end` :113).

## 10. Non-obvious facts worth knowing before changing anything

- **Depth head = camera z; labels and Gaussians = ray distance.** The conversion is `distance_to_depth_scale`
  (`utils/batch.py:126`). Mixing them up moves the scale.
- **One colour per Gaussian.** It is the context-head RGB, trained both by the L1 to the input image
  (`primitive_rgb`) and by the render losses through the affine. Per-camera colour differences belong in the
  affine.
- **Calibration enters in two places only:**
  - the encoder camera token, which is FoV from a pinhole approximation plus pose;
  - the rays that place Gaussians and drive rendering.

  Lens distortion reaches the network only through the rays, never through the token.
- **Cross-view attention has no relative patch position** (same global RoPE position for all image tokens,
  `aa_vit.py:150-156`).
- **The opacity mask is a hard, detached threshold** on p_EGO + p_SKY. Semantic errors on sky and ego therefore
  delete geometry without a gradient through opacity.
- **The motion head is per-image** (one local block). Cross-view information reaches it only through the encoder
  features.
- **The context head's sky pixels have zero opacity**, so the rendered sky comes entirely from the cubemap:
  learned in training, observed in inference. The cubemap differs between the two compositions.
- **The depth confidence channel is computed but unused** by any loss (`decoders.py:324`).

## Suggested reading order

1. `model/kelvin.py:182` `reconstruct_with_supervision`: the whole model on one screen.
2. `model/backbone/encoders.py:109`, then `model/blocks/aa_vit.py:181`: tokens, camera token, alternating
   attention.
3. `model/backbone/decoders.py:299`: heads, activations, layer split.
4. `training/renderer.py:98` and `training/losses.py:103` / `:220`: how the Gaussians are supervised.
5. `training/system.py:309`: how it is wired per batch.
6. `model/static_core.py:92` and `model/inference.py:274`: the released inference path.
