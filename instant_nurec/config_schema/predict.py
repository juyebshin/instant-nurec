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
    source_video: bool = Field(
        default=False,
        description="With render_video on PMT index logs: also write the camera's source images as "
        "<seq>.source.mp4 beside the render, same frames, fps and camera (undistorted; cropped and resized as "
        "the model's input unless video_source_resolution).",
    )
