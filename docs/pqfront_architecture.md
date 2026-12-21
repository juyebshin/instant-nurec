# pq-front architecture: the released point-query front model, as upstream ships it

This doc follows one `--model pq-front` inference pass through the **original Instant NuRec code**. It covers how
the selective point-query decoder turns the shared encoder's features into sparse Gaussians, and what happens to
them up to export. It is the point-query companion to `architecture.md`, which covers the dense model.

**Code version.** Everything here describes upstream `main` at `f2ecafc`, which is `origin/main` and the commit
`pmt-finetune` branched from. Line numbers are for that commit: read a file with `git show f2ecafc:<path>`. This
branch has since changed some of the behaviour below (point-query fine-tuning and `--index-path` support,
2026-12-16, see the point-query row of `docs/TRAINING.md`; `--include-dynamic` for pq-front and the
`pq-multiview` profile, 2026-12-17, see `README.md`). Those changes are not described here.

**Shapes** below assume the pq-front contract (`pretrained.py:84-93`):
- one camera, `camera_front_wide_120fov`, × T = 18 frames, so V = 18 images, at 784 × 448 (W × H);
- patch size 14, so a 32 × 56 token grid per image;
- B = 1 item per chunk (inference); `scene_rescale` = 0.15.

## 0. The pass at a glance

```
cli.main --model pq-front                         decoder = KelvinPointQueryCADecoderConfig, camera and size fixed
make (model/__init__.py:146)                      KelvinStaticCore + released .pth, strict=True
KelvinInferenceModel.reconstruct (inference.py:274)
  └─ KelvinStaticCore.forward (static_core.py:92)
       ├─ encoder stem + camera token (fp32), ViT (bf16)    -> 4 feature maps (1,18,32,56,1536)
       ├─ dense depth head, dense context head (fp32)        -> per-pixel distance, rgb, normal, semantics
       ├─ observed sky cubemap from SKY-argmax pixels
       ├─ KelvinPointQueryCADecoder.decode_static_gaussians (decoders.py:597)
       │    ├─ build_grid_tokens: regular grid (stride 2) + selected ROAD cells (stride 1)
       │    ├─ queries = embedded world points; keys / values = all 32,256 image tokens of the item
       │    ├─ 3 x CrossAttentionBlock (cross-attention, self-attention among queries, MLP)
       │    └─ gs_linear: 64 Gaussians per query (scale, rotation, opacity)
       │    -> 2,170,368 Gaussian slots, each tied to one source pixel
       └─ per-camera colour affine (bf16)
  ├─ _compute_motion: MOVABLE argmax, or NCore cuboid tracks -> dynamic mask
  └─ static layer = non-dynamic Gaussians; dynamic layer always empty
GaussiansInstantNuRecSystem.predict_step: density prune, optional merge, PLY / sky export (generic)
```

Training has no point-query path: `KelvinInstantNuRec` raises `TypeError` on this decoder (§8).

## 1. Profile and configuration

- **Profile** (`pretrained.py:84-93`):
  - weights `pth/instant_nurec_pq_road_1.0.0.pth`;
  - context camera `camera_front_wide_120fov` only (`supported_camera_counts=(1,)`);
  - 784 × 448, 18 frames, `motion_depth=1`, `decoder_kind="point-query"`.
- **CLI** (`cli.py`):
  - `--include-dynamic` is refused for pq-front (`:190`);
  - the decoder config is `KelvinPointQueryCADecoderConfig(motion_depth=1)` with every other field at its
    default (`:252-256`);
  - the help text states that pq-front is fixed to `camera_front_wide_120fov` (`:119`).
- **Config validation** (`config_schema/instantnurec.py:70-90`):
  - the decoder kind must match the profile;
  - for point-query, the predict dataset's `context_camera_ids` must equal the profile's exactly. Any other
    camera, or more than one, fails.
- **Decoder config** (`config_schema/models.py:88`), the released defaults:
  - `ca_depth` 3, `use_qk_norm` true, `layer_scale_init_values` 1e-4;
  - `xyz_downsample_stride` 2, `grid_center_stride` 8;
  - `road_xyz_downsample_stride` 1, `road_token_threshold` 1.0, `road_max_tokens_per_view` 512;
  - the shared DPT fields (`dpt_dim` 128, `dpt_reassemble_hidden_dims`, `dpt_chunk_size` 4) as the dense decoder.
- **`make`** (`model/__init__.py:146`):
  - refuses dynamic inference for a non-pixel-aligned profile (`:158`);
  - builds `KelvinStaticCore(config.model)` and loads the released `.pth` with `strict=True` (`:169-172`);
  - upstream has no fine-tuned checkpoint path, only the released weights.

## 2. Module layout: what point-query keeps and what it replaces

`KelvinPointQueryCADecoder` (`decoders.py:530`) subclasses `KelvinDPTDecoder`. It builds every dense head through
the parent constructor and then **deletes the dense Gaussian head** (`del self.gaussians_head`, `:554`). The class
docstring says the module tree intentionally matches the released checkpoint.

| Module | Dense (pa-*) | Point-query |
|---|---|---|
| Encoder (`KelvinDAv3Encoder`) | yes | yes, same modules |
| `depth_head` (distance + confidence) | yes | yes |
| `rgb_fusion` + `context_head` (rgb, normal, semantic logits) | yes | yes |
| `context_motion_head` | yes | in the weights, **never run** by pq-front inference (§6) |
| `gaussians_head` (dense DPT: scale, rotation, opacity per pixel) | yes | **deleted** |
| `xyz_embed`, `ca_kv_proj`, `ca_feature_norm`, `ca_kv_projector`, `ca_blocks`, `gs_linear` | no | yes: the selective Gaussian head |
| `post_processing` (per-camera affine) | yes | yes |
| learned `sky.*` | not in released weights | not in released weights |

**Released weights** (compared state dict by state dict, 2026-12-16, against `instant_nurec_pa_front_1.1.0.pth`):
- 608 tensors. The 512 shared with pa-front all have the same shapes. pa-front's 62 `gaussians_head` tensors are
  absent, and 96 cross-attention-head tensors are added.
- Bit-identical to pa-front: all 205 `encoder.vit` tensors, `encoder.patch_embed_img` and `encoder.embed_camera`.
- Different from pa-front: `depth_head`, `context_head`, `rgb_fusion`, `context_motion_head` (95 of its 97 tensors)
  and `post_processing`.

So the released pq model shares pa-front's encoder and carries its own depth, context, motion and affine heads.

## 3. Encoder and dense heads: `KelvinStaticCore.forward` (`static_core.py:92`)

`forward` runs under `@torch.autocast("cuda", enabled=False)` (`:91`), with these precisions:
- **Encoder stem in fp32:** patch embedding (`:124`) and camera token (`:126`).
- **ViT in bf16 for point-query, fp16 for pixel-aligned** (`:129-130`). Output: the four multiscale feature maps
  (1, 18, 32, 56, 1536) and their class tokens. `architecture.md` §3 describes the encoder.
- **Depth head in fp32** (`:145`). `pred_depth = exp(d − log 0.15)`: metric camera z, as in the dense model.
- **Context head in fp32** (`:152`): rgb (sigmoid), world normal (normalised) and semantic logits;
  `semantic_argmax` (`:165`).
- **Observed sky** (`:170`): a cubemap filled with the context RGB of SKY-argmax pixels. It is the same as
  pa-front's, because pq-front has no learned sky head either.
- **Full-resolution world points** (`:186-187`): `distance = pred_depth / distance_to_depth_scale`, then
  `full_xyz = ray_origin + ray_dir × distance`. These are the points the dense model would place, one per pixel.

The decoder then receives `full_xyz`, the context rgb, normals and semantic logits, all (1, 18, 448, 784, ·), and
the four feature maps (`:188`).

## 4. Query tokens: `build_grid_tokens` (`grid_tokens.py:126`)

`decode_static_gaussians` (`decoders.py:597`) first computes per-pixel inputs:
- softmax and argmax of the semantic logits (`:623-624`);
- `valid_mask = 1 − p_EGO − p_SKY` (`:625`; `kelvin_primitive.py:52`), a **soft** value in [0, 1];
- `source_indices` (`:626`): each pixel's flattened index in (V · H · W) order.

A token is a cell of `cell_size × cell_size` = 8 × 8 pixels, taken after striding. It carries the cell's 64 world
points as its query, and it emits 64 Gaussians, one at each of those points. Two groups of tokens are built:

**Regular tokens** (`decoders.py:642`, stride 2):
- the image is strided to every second row and column, 224 × 392 (`grid_tokens.py:96`);
- the strided image is cut into 8 × 8 cells (`:100`): 28 × 49 = 1,372 tokens per view, 24,696 per item;
- one Gaussian per 2 × 2 pixel block: **1,580,544 Gaussians** per item;
- a remainder that does not fill a cell is cropped (`:159`). 784 × 448 leaves none.

**Selective ROAD tokens** (`decoders.py:652-660`, stride 1):
- candidates are full-resolution 8 × 8 cells: 56 × 98 = 5,488 per view;
- a cell is eligible when at least `road_token_threshold` = 100% of its 64 pixels have ROAD argmax
  (`grid_tokens.py:181`);
- per view, up to 512 eligible cells are drawn **at random** (`torch.rand_like` then `topk`, `:184-187`);
- every view emits exactly 512 slots. Slots without an eligible cell get validity 0 (`:203-205`), so their
  Gaussians have opacity 0;
- one Gaussian per pixel in a selected cell: **589,824 slots** per item (18 × 512 × 64).

Both groups are concatenated: regular first, then ROAD (`decoders.py:664`, `:684`). The total is 33,912 queries
and **2,170,368 Gaussian slots**, against 6,322,176 Gaussians for dense pa-front at the same input (34%).

**Per-Gaussian values taken from the dense heads**, by gathering at the source pixel (`grid_tokens.py:196-213`):
- position: `full_xyz`, the dense depth;
- rgb, normal and semantic class: the context head;
- validity: the soft mask × token validity;
- `source_indices`.

## 5. Cross-attention head (`decoders.py:665-688`)

1. **Queries** (`:665`). Each token's 64 world points, in metric world coordinates, are flattened to 192 values,
   then `xyz_embed` (Linear 192 → 1536, then LayerNorm; `:561`). A query knows where its points are, but not
   which image they came from.
2. **Keys and values** (`:667-674`):
   - the four feature maps are concatenated on channels (4 × 1536) over all V · h · w = 32,256 image tokens of the
     item, every frame;
   - `ca_kv_proj` (Linear, no bias) → `ca_feature_norm` (LayerNorm) → `ca_kv_projector` (k and v projections,
     k-norm).
3. **Three `CrossAttentionBlock`s** (`:675-676`; `model/blocks/attention.py:402`). Each is pre-norm, with layer
   scale on every branch:
   - cross-attention from the queries to the image tokens (qk-norm);
   - **self-attention among all 33,912 queries of the item**;
   - an MLP (ratio 4).
4. **Output** (`:679-688`):
   - `gs_linear` maps 1536 → 64 × 8, rearranged to 64 Gaussians per query, each with scale (3), rotation (4) and
     opacity (1);
   - the activations are the dense head's: scale `exp` with clamping and `scene_rescale`, rotation normalised,
     opacity `sigmoid(x + shift)` (`model/activations.py`);
   - opacity is then multiplied by the detached validity (`:688`).

The head predicts **only shape and opacity**. Position, colour, normal and class come from the dense heads at one
pixel. pq-front's geometry is therefore the dense depth sampled at fewer pixels, not a different geometry.

`decode_static_gaussians` returns `KelvinPointQueryDecoderReturn` (`decoders.py:76`): positions, rotations,
scales, densities, rgb, semantic class, normals and `source_indices`, each (1, 2,170,368, ·).

## 6. Static / dynamic split and packaging: `KelvinInferenceModel.reconstruct` (`inference.py:274`)

- **Affine** (`static_core.py:218`): the per-camera colour affine runs under bf16 autocast for point-query. The
  pixel-aligned path runs it without autocast.
- **Dynamic mask** (`_compute_motion`, `inference.py:150`):
  - without cuboid tracks: MOVABLE argmax (`:175`);
  - with NCore cuboid tracks (the default `--motion-source tracks`): a Gaussian is dynamic when it is MOVABLE and
    associates with a track flagged DYNAMIC (`:177-205`). The association uses each Gaussian's own ray timestamp,
    read through `source_indices` (`:179-183`). This is the only place `source_indices` is used.
- **Layers** (`:302-321`):
  - the static layer is every non-dynamic Gaussian;
  - **the dynamic layer is always empty** (`_empty_dynamic_layer`, `:312`), because `include_dynamic` cannot be
    set for pq-front;
  - moving actors are therefore **deleted**, not moved. MOVABLE Gaussians outside any dynamic box (parked cars,
    when tracks are given) stay in the static layer.
- **Motion head**: learned motion needs `include_dynamic`, so pq-front never runs `context_motion_head`. Its
  weights are loaded and unused.

## 7. Export

Nothing in `predict/` or `model/system.py` checks for point-query. A pq-front primitive goes through the same
steps as a dense one (`architecture.md` §9):
- `preprocess_for_export` (`kelvin_primitive.py:472`) prunes Gaussians with density ≤ `density_prune_threshold`
  (default 0.01, `config_schema/models.py:29`). Unused ROAD slots (opacity 0) are removed here;
- optional merge and voxelisation, then the PLY and sky export.

## 8. Training

Upstream cannot train pq-front:
- `KelvinInstantNuRec.__init__` raises `TypeError` for a point-query decoder config (`kelvin.py:53-57`) and points
  to `KelvinStaticCore` for inference;
- the support table in `docs/TRAINING.md` (`:15`) lists point-query with standalone inference "yes" and
  standalone training "no";
- `docs/TRAINING.md:74` describes point-query as "a one-stage frozen-encoder path with sparse cross-attention",
  a recipe that is not included.

The released pq ViT being bit-identical to pa-front's (§2) fits that description. Nothing in the repo shows how the
cross-attention head or the retrained dense heads were trained.

## 9. Point-query vs dense pa-front at the same input

| | pa-front (dense) | pq-front (point-query) |
|---|---|---|
| Gaussians per item (784 × 448, T = 18) | 6,322,176, one per pixel | 2,170,368 slots: one per 2 × 2 pixels, plus every pixel of up to 512 all-ROAD 8 × 8 cells per view |
| Scale, rotation, opacity | `gaussians_head`, a per-pixel DPT | cross-attention queries over all image tokens of the item |
| Position, rgb, normal, class | dense heads, per pixel | the same dense heads, at the source pixel |
| Opacity mask | hard: `(1 − p_EGO − p_SKY) > 0.5`, detached (`decoders.py:436`) | soft: × (1 − p_EGO − p_SKY), detached (`:688`) |
| ViT precision (inference) | fp16 | bf16 |
| Affine precision | no autocast | bf16 |
| Dynamic actors | kept as a dynamic layer with `--include-dynamic` | always removed |
| Run-to-run determinism | deterministic | ROAD cells drawn at random; repeatable only through the seed `run_predict` sets (`predict/run.py:40`) |
| Training in this repo | yes (`KelvinInstantNuRec`) | no |

## 10. Non-obvious facts worth knowing

- **ROAD pixels at even coordinates are covered twice.** A selected ROAD cell contains pixels that a regular token
  also covers. Each such pixel gets two Gaussians at the same position, with the same colour, normal and class but
  different shape and opacity, one from each query. Nothing removes the duplicates. They make up a quarter of
  every selected ROAD cell's Gaussians.
- **The ROAD selection depends on the semantic argmax**, which requires all 64 pixels of a cell to be ROAD. Road
  edges, markings classified as something else and cells cut by an object never get the dense treatment.
- **A query's only positional input is its world points.** These are metric coordinates in the batch's world frame,
  so the head is not translation-invariant: the same scene in a different frame gives different queries.
- **Self-attention runs over all queries of an item.** Its cost grows with V × tokens per view (33,912 queries
  here), unlike the dense head, which works one image at a time.
- **The camera contract is a name check.** For point-query, `InstantNuRecConfig` compares camera IDs with
  `("camera_front_wide_120fov",)`. Nothing checks the camera's intrinsics.

## Suggested reading order

1. `pretrained.py:84`, `cli.py:185-270`: what `--model pq-front` fixes.
2. `model/static_core.py:92-240`: the whole inference model, dense and point-query branches side by side.
3. `model/backbone/decoders.py:530-700`: the point-query head.
4. `model/backbone/grid_tokens.py:126-213`: how pixels become queries and Gaussians.
5. `model/blocks/attention.py:402`: the decoder block.
6. `model/inference.py:150-321`: dynamic masking and packaging.
