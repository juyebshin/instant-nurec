# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from typing import Literal

from instant_nurec.config_schema.base_schema import BaseConfigSchema, Field


class PrimitiveMergeConfig(BaseConfigSchema):
    """
    Configuration for primitive merging. It typically contains the following stages:
    1. Transform each primitive to a reference frame (defined by the first chunk); filtering is done per-chunk via model.export_preprocess.
    2. Merge primitives into a single primitive with frustum-ownership de-overlap so GS from one chunk do not interfere with others.
    3. (Optional) Apply KL-optimal voxelization to collapse co-located Gaussians, iterating until the static-layer count lands in [0.9 * target_n_gaussians, target_n_gaussians].
    """

    enabled: bool = Field(default=False, description="Whether to enable primitive merging")
    frustum_ownership_max_diff_m: float = Field(
        default=5.0,
        description="Maximum distance in meters between the distances from one GS to non-owned chunks and owned chunks",
        ge=0.0,
    )
    own_camera_ids: list[str] | None = Field(
        default=None,
        description="Off (None): every context camera's Gaussians are kept and every context camera's frustum takes "
        "part in ownership, the released behaviour. Set: the model still reads every context camera, but only "
        "the static Gaussians predicted from these cameras' pixels are kept, and only these cameras' frusta decide "
        "ownership (e.g. the forward cameras of an 8-camera rig, whose rear cameras otherwise claim the space ahead "
        "of earlier chunks). Dynamic layers are not filtered. Each id must be a context camera.",
        min_length=1,
    )
    enable_voxelization: bool = Field(
        default=False,
        description="Whether to apply KL-optimal voxelization to merge nearby Gaussians post-merge",
    )
    voxel_size: float = Field(
        default=0.1,
        description="Initial voxel edge length (scene units) for the iterative voxelization search; doubled when the result exceeds target_n_gaussians, halved when below 0.9 * target_n_gaussians.",
        gt=0.0,
    )
    target_n_gaussians: int = Field(
        default=2_000_000,
        description="Target post-voxelization static-Gaussian count. The iterative search returns when the count lands in [0.9 * target, target].",
        gt=0,
    )
    max_voxelization_iterations: int = Field(
        default=20,
        description="Cap for the iterative voxel-size search. When exceeded, the latest voxelization is returned with a WARNING log.",
        gt=0,
    )
    accumulate_dynamic: bool = Field(
        default=False,
        description="Off: the merged dynamic layer as reconstructed, each Gaussian shown around its own source frame "
        "(released behaviour). On: every box instance's dynamic Gaussians from all frames are moved into each frame "
        "of the reference camera within the instance's life, by its box poses (motion_source tracks) or by a rigid "
        "motion integrated from its Gaussians' learned motion (learned; the boxes then only group the Gaussians); "
        "see instant_nurec/predict/dynamic_accumulate.py. Needs include_dynamic and cuboid tracks in the batch.",
    )
    accumulate_voxel_size_m: float = Field(
        default=0.05,
        description="With accumulate_dynamic: edge (m) of the KL-optimal voxel merge of each instance's Gaussians in "
        "its own frame before they are copied into every frame; 0 keeps them all.",
        ge=0.0,
    )
    keep_parked_unmerged: bool = Field(
        default=False,
        description="Off: every static Gaussian goes through the voxel merge (released behaviour). On: the static "
        "Gaussians inside a parked box (a cuboid track not DYNAMIC in any chunk, at any of its poses, its dims grown "
        "by the model's cuboid padding) skip the merge and are kept at full resolution; target_n_gaussians then "
        "applies to the rest. Needs cuboid tracks in the batch.",
    )
    recolor_static_layer: bool = Field(
        default=False,
        description="Off: the merged static layer keeps each chunk's colours as predicted, while the dynamic layers "
        "and sky get the chunk's Y_i^-1 colour transform into the reference chunk's affine (released behaviour: the "
        "ownership mask copies the static layer before the transform). On: each chunk's static Gaussians get the same "
        "Y_i^-1, so the merged affine renders them as their own chunk's affine did.",
    )
    coverage_gate: bool = Field(
        default=False,
        description="Off: frustum ownership decides which chunk's static Gaussians are kept (released behaviour). On "
        "(instant_nurec/predict/coverage_gate.py, ReMemSplat's spatial memory as an untrained hard mask): chunks are "
        "merged in time order, the static scene kept so far is rendered into each of chunk k's context frames, and "
        "chunk k's static Gaussians whose source pixel lies in a covered cell (coverage_*) are dropped; frustum "
        "ownership is not applied. Needs source-tagged static layers, which the predict loop then makes.",
    )
    coverage_cell_px: int = Field(
        default=16,
        description="With coverage_gate: edge of the square pixel cell the coverage is judged on (16 = the area one "
        "pq-front query token covers).",
        gt=0,
    )
    coverage_min_opacity: float = Field(
        default=0.5,
        description="With coverage_gate: a cell is covered only if the kept scene's mean opacity there is at least this.",
        ge=0.0,
        le=1.0,
    )
    coverage_max_error: float = Field(
        default=0.1,
        description="With coverage_gate: a cell is covered only if the kept scene's mean absolute RGB error against the "
        "input image (colours in [0, 1], sky and affine composited) is at most this.",
        ge=0.0,
    )
    sky_merge_observed: bool = Field(
        default=False,
        description="Off: the merged sky cubemap averages the chunks' skies weighted by their softened sky masks plus "
        "0.01 (released behaviour). On: each texel averages only the chunks whose unsoftened observed-sky mask "
        "covers it (primitive.sky_cubemap_observed); texels no chunk observed keep the released rule "
        "(outputs/merge_diag/sky_followup_pqfront/RESULTS.md). Needs the observed masks, which inference makes.",
    )
    sky_carve: bool = Field(
        default=False,
        description="Off: no visibility filter (released behaviour). On (instant_nurec/predict/sky_carve.py): after "
        "ownership, a chunk's static Gaussian is dropped when its centre projects onto open sky in at least "
        "sky_carve_min_votes context frames of other chunks. Open sky: that chunk's own render has opacity below "
        "sky_carve_max_opacity over a sky_carve_window_px square, and its unsoftened observed-sky mask covers the "
        "pixel's ray. Needs the observed masks, which inference makes.",
    )
    sky_carve_max_opacity: float = Field(
        default=0.1, description="With sky_carve: open-sky opacity bound of the deciding chunk's render.", ge=0.0, le=1.0
    )
    sky_carve_window_px: int = Field(
        default=3, description="With sky_carve: every pixel of this odd square must be open.", gt=0
    )
    sky_carve_min_votes: int = Field(
        default=2, description="With sky_carve: open-sky frames needed to drop a Gaussian.", gt=0
    )
    sky_carve_frame_stride: int = Field(
        default=1,
        description="With sky_carve: decide from every k-th context frame of each chunk (1: all). A stride of 2 "
        "leaves the odd frames out of the decision, for a held-out check.",
        gt=0,
    )
    sky_carve_min_distance_m: float = Field(
        default=0.0,
        description="With sky_carve: a frame votes only for Gaussians whose centre is at least this far (metres) from "
        "its camera centre, so near structures the deciding chunk leaves open are kept. 0: every distance votes.",
        ge=0.0,
    )
    sky_carve_keep_surface_votes: int = Field(
        default=0,
        description="With sky_carve: keep a Gaussian, whatever its open-sky votes, when at least this many of the "
        "voting context frames of other chunks see a surface at its centre: that chunk's own render is at least "
        "sky_carve_surface_min_opacity opaque at the centre's pixel, and its expected hit distance is within "
        "sky_carve_surface_rel_tol of the centre's distance from the camera (outputs/merge_diag/carve_damage_00885/"
        "RESULTS.md). 0: off, the carve decides on open-sky votes alone.",
        ge=0,
    )
    sky_carve_surface_rel_tol: float = Field(
        default=0.1,
        description="With sky_carve_keep_surface_votes: relative distance tolerance of a surface vote.",
        gt=0.0,
    )
    sky_carve_surface_min_opacity: float = Field(
        default=0.5,
        description="With sky_carve_keep_surface_votes: render opacity a surface vote needs at the centre's pixel.",
        gt=0.0,
        le=1.0,
    )
    sky_carve_keep_lidar_points: int = Field(
        default=0,
        description="With sky_carve: keep a Gaussian, whatever its open-sky votes, when at least this many LiDAR "
        "returns lie within sky_carve_keep_lidar_radius_m of its centre (outputs/merge_diag/carve_voters_00885/"
        "RESULTS.md: the carve drops real structure that far views show at sky brightness). 0: off. Needs the returns "
        "passed to KelvinPrimitiveMerge.merge_primitives_and_batch (lidar_points_world); no CLI input supplies them.",
        ge=0,
    )
    sky_carve_keep_lidar_radius_m: float = Field(
        default=0.5,
        description="With sky_carve_keep_lidar_points: radius (metres) around a Gaussian's centre that counts returns.",
        gt=0.0,
    )


class PredictConfig(BaseConfigSchema):
    """
    Configuration for inference functionality typically used only in "predict" mode.
    """

    include_dynamic: bool = Field(
        default=False,
        description="Retain dense PA motion layers and export a world-aligned .dynamic.npz sidecar.",
    )
    motion_source: Literal["tracks", "learned"] = Field(
        default="tracks",
        description="Dynamic motion from NCore cuboid tracks or the model motion head. Learned mode ignores tracks.",
    )
    primitive_merge: PrimitiveMergeConfig = Field(
        default_factory=PrimitiveMergeConfig, description="Configuration for primitive merging"
    )
    checkpoint_path: str | None = Field(
        default=None,
        description="Off: the released weights (INSTANT_NUREC_FULL_PT or Hugging Face). Set: these weights instead, "
        "a weights-only .pth or a fine-tune's Lightning .ckpt; the semantic head width is read from the weights.",
    )
    render_preview: bool = Field(
        default=False,
        description=(
            "Render the first context camera frame for each exported chunk with its calibrated "
            "NCore F-theta geometry, "
            "including the observation-derived sky cubemap. Requires the render extra."
        ),
    )
    render_video: bool = Field(
        default=False,
        description=(
            "Render all original frames from the first context camera with its calibrated "
            "NCore F-theta trajectory, including the observation-derived sky cubemap. Requires "
            "one complete merged sequence, the render extra, and ffmpeg."
        ),
    )
    save_video_frames: bool = Field(
        default=False,
        description="With render_video, also write every video frame as a PNG to images/ next to the MP4, "
        "named <source timestamp us>.png.",
    )
    save_video_opacity: bool = Field(
        default=False,
        description="With render_video, also write every video frame's rendered Gaussian opacity (before the sky "
        "composite) as an 8-bit grayscale PNG to opacity/ next to the MP4 (255 = opaque), named as images/.",
    )
    video_source_resolution: bool = Field(
        default=False,
        description="With render_video on PMT index logs: render on the index's own pinhole camera (K / wh, e.g. "
        "OpenScene's undistorted 1920x1080) instead of the model's cropped and resized input camera.",
    )
    proximity_render: bool = Field(
        default=False,
        description="With render_video: also render <seq>.proximity.mp4 (and proximity_images/ with "
        "save_video_frames) from each chunk's nearest copies plus its own-last copies "
        "(instant_nurec/predict/proximity_render.py): one extra pass per frame position per chunk, static layer and "
        "sky only. With a presence-split head (KelvinDPTDecoderConfig.presence_split) each chunk's presence copies "
        "stand in for its own-last copies, so there is no extra forward. Also writes <seq>.proximity.pt, the sidecar "
        "behind tools/viewer.py's 'rgb (proximity)' mode. Off: no extra pass; every other output is the same "
        "either way.",
    )
    proximity_render_dynamic: bool = Field(
        default=False,
        description="With proximity_render and include_dynamic: also render <seq>.proximity_dynamic.mp4 (and "
        "proximity_dynamic_images/ with save_video_frames), the proximity render with the merged dynamic layer "
        "drawn as in <seq>.render.mp4 (the same Gaussians at each frame's mid-exposure time). Static and dynamic are "
        "rasterised apart and composited per pixel in the order of their expected ray distance "
        "(proximity_render.depth_composite). Off: no extra video; every other output, <seq>.proximity.mp4 and the "
        "static-only .proximity.pt sidecar included, is the same either way.",
    )
    source_video: bool = Field(
        default=False,
        description="With render_video on PMT index logs: also write the camera's source images as "
        "<seq>.source.mp4 beside the render, same frames, fps and camera (undistorted; cropped and resized as "
        "the model's input unless video_source_resolution).",
    )
