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

import logging

from typing import Literal

from instant_nurec.config_schema.base_schema import BaseConfigSchema, Field


logger = logging.getLogger(__name__)


class NCoreInstantNuRecCuboidTracksParamsConfig(BaseConfigSchema):
    track_min_travel_distance_m: float = Field(default=1.5, ge=0.0)
    track_min_centroid_rig_dist_m: float = Field(
        default=3.0,
        ge=0.0,
        description="Distance threshold for cubic tracks to be considered self-classifications to skip [m]",
    )
    track_extrapolate_timestamps_us: int = Field(
        default=int(1e6),
        description="Extrapolate the track by this many timestamps in the past and future (to improve interpolation coverage)",
    )
    track_label_source: Literal["AUTOLABEL", "EXTERNAL", "GT_SYNTHETIC", "GT_ANNOTATION"] = Field(default="AUTOLABEL")


class AdaptiveSequentialFrameBatchSamplerConfig(BaseConfigSchema):
    """Adaptive sequential frame-batch sampler config.

    Release profiles supply this value. Each current profile uses 18 frames per
    camera, and the total model view dimension is this value multiplied by the
    context-camera count.
    """

    name: Literal["adaptive_sequential", "uniform"] = "adaptive_sequential"
    n_frames_per_sample: int = Field(
        default=18,
        gt=0,
        description="Number of frames in each model input sample.",
    )

    n_samples_per_sequence: int = Field(
        default=8,
        description=(
            "Maximum number of time-chunks processed per sequence. Clips longer than "
            "n_samples_per_sequence * n_frames_per_sample * max_frame_gap_timestamp_us "
            "(approx 108 s with defaults) are truncated and the sampler logs a WARNING "
            "naming the dropped chunk count and the value needed to cover the full clip -- "
            "bump this for long clips."
        ),
    )
    max_frame_gap_timestamp_us: int = Field(
        default=750_000,
        description=(
            "Max spacing (us) between adjacent frames inside one sample. Multiplied by "
            "n_frames_per_sample, this sets each chunk's max timespan; tighter values "
            "mean more chunks needed to cover a clip."
        ),
    )
    frame_gap_timestamp_us: int = Field(
        default=500_000,
        gt=0,
        description="Fixed timestamp gap used when name=uniform (the reference training sampler).",
    )
    chunk_overlap_frames: int = Field(
        default=0,
        ge=0,
        description=(
            "Frame slots shared by consecutive chunks (name=adaptive_sequential only; must be below "
            "n_frames_per_sample). 0 keeps the upstream non-overlapping chunks. With K > 0, chunk i starts at slot "
            "i * (n_frames_per_sample - K), so each boundary is seen up close by both neighbours, as the paper's "
            "merge assumes; the shared frames are kept once in the merged batch."
        ),
    )


class CameraSubsamplerConfig(BaseConfigSchema):
    """Image dimensions expected by the selected release profile."""

    frame_width: int = Field(
        default=784,
        gt=0,
        description="Width after aspect-preserving resize and center crop.",
    )
    frame_height: int = Field(
        default=448,
        gt=0,
        description="Height after aspect-preserving resize and center crop.",
    )


class SupervisionFrameBatchConfig(BaseConfigSchema):
    """Training-only novel-view sampling relative to each context chunk."""

    n_frames_per_camera: int = Field(
        default=0,
        ge=0,
        description="Supervision frames per camera. Zero keeps predict-mode behavior.",
    )
    camera_subsampler: CameraSubsamplerConfig = Field(default_factory=CameraSubsamplerConfig)
    prepend_timestamps_us: int = Field(default=0, ge=0)
    append_timestamps_us: int = Field(default=0, ge=0)
    sample_strategy: Literal["random", "stratified"] = "random"
    include_context_frames: bool = Field(
        default=False,
        description="Union context frame indices into the sampled supervision batch.",
    )


class NCoreAuxDataConfig(BaseConfigSchema):
    """Optional adjacent NCore auxiliary labels used by training losses."""

    enabled: bool = False
    enabled_context: bool = False
    semantic_segmentation: bool = True
    depth: bool | str = Field(
        default=True,
        description=(
            "True to load adjacent NCore depth, False to disable depth, or a path "
            "to override the adjacent depth store. Supported template variable: {{clip_id}}."
        ),
    )
    egomask: bool = True


class ExternalSupervisionCameraIdConfig(BaseConfigSchema):
    """Camera stored in a sequence-relative external NCore V4 archive."""

    ncore_path: str = Field(
        description="Path to the external NCore archive, relative to the sequence JSON directory."
    )
    camera_id: str
    unique_sensor_idx: int = Field(
        ge=0,
        description="Context-camera affine index intentionally shared by this supervision camera.",
    )
    sample_ratio: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Additional frame downsampling ratio after supervision sampling.",
    )


class NCoreInstantNuRecDatasetConfig(BaseConfigSchema):
    """NCore V4 sequence configuration for prediction and training.

    Supply either ``ncore_json_paths`` directly or an official-style
    ``ncore_json_list_path`` manifest. Relative manifest entries can be
    anchored with ``ncore_json_base_path``.
    """

    ncore_json_paths: list[str] = Field(
        default_factory=list,
        description="Absolute paths to ncorev4 sequence metadata JSON files.",
    )
    ncore_json_list_path: str | None = Field(
        default=None,
        description="Path to a newline-delimited manifest of NCore V4 sequence JSON files.",
    )
    ncore_json_base_path: str | None = Field(
        default=None,
        description="Optional base used to resolve relative entries in ncore_json_list_path.",
    )
    open_consolidated: bool = Field(default=True)
    camera_max_fov_deg: float = Field(
        default=190.0,
        description="For FTheta and OpenCVFishEye camera models, this is used to control the max camera angle, such that "
        "max_angle = min(max_fov / 2, camera_model.max_angle). This will make boundary pixels classified as invalid",
    )
    n_camera_mask_dilation_iterations: int = Field(default=10)

    camera_subsampler: CameraSubsamplerConfig = Field(
        default_factory=CameraSubsamplerConfig,
        description="Image resize and crop applied before model inference.",
    )

    context_camera_ids: list[str | ExternalSupervisionCameraIdConfig] = Field(
        default_factory=lambda: ["camera_front_wide_120fov"],
        description="A list of camera ids, such as `camera_front_wide_120fov`",
    )

    frame_batch_sampler: AdaptiveSequentialFrameBatchSamplerConfig = Field(
        default_factory=AdaptiveSequentialFrameBatchSamplerConfig,
    )
    supervision_camera_ids: list[str | ExternalSupervisionCameraIdConfig] = Field(
        default_factory=lambda: ["camera_front_wide_120fov"],
        description="A list of camera ids, such as `camera_front_wide_120fov`. This is also used to determine the canonical order of cameras in unique sensor idx",
    )
    supervision_frame_batch: SupervisionFrameBatchConfig = Field(
        default_factory=SupervisionFrameBatchConfig,
        description="Independent supervision sampling used by full-model training.",
    )

    cuboid_tracks_params: NCoreInstantNuRecCuboidTracksParamsConfig = Field(
        default_factory=NCoreInstantNuRecCuboidTracksParamsConfig,
    )
    aux_data: NCoreAuxDataConfig = Field(default_factory=NCoreAuxDataConfig)

    def model_post_init(self, __context) -> None:
        if not self.ncore_json_paths and self.ncore_json_list_path is None:
            raise ValueError("Either ncore_json_paths or ncore_json_list_path must be provided")


class OutsideSupervisionConfig(BaseConfigSchema):
    """Cross-window supervision: extra RGB-only frames from outside the context window (PMT index, training).

    Per camera, ``frames_per_camera`` frames without depth (on OpenScene: the 10 Hz sweeps, ``--openscene-sweeps``
    index) whose time is ``offset_min_us`` to ``offset_max_us`` before the window's first or after its last context
    time; the side is drawn among the sides that have such frames, then a frame on it. They join the supervision batch
    and render the static layer and sky only. Not supervised there (INVALID): the ego vehicle (the camera's majority
    keyframe EGO mask), annotated boxes moving faster than 0.5 m/s or of an always-moving class (projected, dilated),
    and pixels whose rendered point lies where no context frame saw it (``training/cross_window.py``).
    """

    frames_per_camera: int = Field(default=2, ge=1)
    offset_min_us: int = Field(default=250_000, ge=0)
    offset_max_us: int = Field(default=2_500_000, gt=0)

    def model_post_init(self, context, /) -> None:
        if self.offset_max_us <= self.offset_min_us:
            raise ValueError("outside_supervision: offset_max_us must exceed offset_min_us")


class PMTIndexDatasetConfig(BaseConfigSchema):
    """Non-NCore logs (AV2 / nuScenes / Waymo / OpenScene) from per-log index pickles written by
    ``tools/index_export/export_index.py`` (``data/index/``).

    Context: ``n_frames_per_sample`` frames of every camera, ``frame_gap_us`` apart on the
    first camera's timeline, other cameras at their nearest frame. Supervision: as
    ``SupervisionFrameBatchConfig`` (independent frames per camera inside the context span).
    """

    index_paths: list[str] = Field(min_length=1, description="Per-log index pickles, or directories of them")
    camera_ids: list[str] = Field(min_length=1, description="Context = supervision cameras; first is the reference")
    camera_subsampler: CameraSubsamplerConfig = Field(default_factory=CameraSubsamplerConfig)
    n_frames_per_sample: int = Field(default=8, ge=1)
    n_samples_per_sequence: int = Field(default=10, ge=1)
    frame_gap_us: int = Field(default=500000, gt=0)
    context_requires_depth: bool = Field(
        default=True, description="Draw context frames only from frames that have a depth label"
    )
    depth: bool = True
    semantic_segmentation: bool = True
    semantic_remap: dict[int, int] = Field(
        default_factory=dict,
        description="Class -> class, applied after the index's semantic_lut (unlisted classes and 255 unchanged). "
        "{5: 3, 6: 3, 7: 0} trains the released 5-class head: LANE, CROSSWALK -> ROAD, BOUNDARY -> OTHERS",
    )
    cuboid_tracks: NCoreInstantNuRecCuboidTracksParamsConfig | None = Field(
        default=None,
        description="Off by default. Set: build cuboid tracks from the index's annotated boxes (OpenScene) as the NCore "
        "loader does, which supervises the motion head (primitive_velocity) and moves the dynamic layer by the boxes. "
        "track_label_source is unused (index boxes are annotations).",
    )
    track_dynamic_any_chunk: bool = Field(
        default=False,
        description="Off: a track is DYNAMIC when it travels over track_min_travel_distance_m within the sample's "
        "window (as the NCore loader). On (run_inference --index-path; needs cuboid_tracks and frame_batch_sampler): "
        "also when that rule makes it DYNAMIC in any other chunk of the log. A vehicle stopped in one chunk and "
        "moving in another then stays in the dynamic layer, instead of a static layer that the chunk merge drops "
        "where later chunks see its spot empty.",
    )
    supervision_frame_batch: SupervisionFrameBatchConfig = Field(default_factory=SupervisionFrameBatchConfig)
    outside_supervision: OutsideSupervisionConfig | None = Field(
        default=None,
        description="Off by default. Set (training, with supervision_frame_batch on): add RGB-only frames from "
        "outside the context window to the supervision batch (OutsideSupervisionConfig).",
    )
    frame_batch_sampler: AdaptiveSequentialFrameBatchSamplerConfig | None = Field(
        default=None,
        description="Off (training: one random n_frames_per_sample chain per sample, frame_gap_us apart). Set "
        "(predict, run_inference --index-path): each log is split into sequential chunks that cover it, as the NCore "
        "predict loader does (its n_samples_per_sequence = max chunks; n_frames_per_sample stays this config's), and "
        "the world origin moves to the log's first rig pose so exported float32 positions stay precise.",
    )


class NCoreMixtureComponentConfig(BaseConfigSchema):
    sample_ratio: float = Field(default=1.0, ge=0.0)
    config: NCoreInstantNuRecDatasetConfig | PMTIndexDatasetConfig  # PMT: e.g. AV2 + nuScenes + Waymo, own camera sets


class NCoreMixtureDatasetConfig(BaseConfigSchema):
    """Official-style named mixture of independently configured NCore datasets."""

    mixture: dict[str, NCoreMixtureComponentConfig] = Field(min_length=1)


NCoreTrainDatasetConfig = PMTIndexDatasetConfig | NCoreInstantNuRecDatasetConfig | NCoreMixtureDatasetConfig




class InstantNuRecSplitsConfig(BaseConfigSchema):
    """Splits configuration. Predict-only keeps just the predict
    split; pydantic ``extras="ignore"`` drops the train/val/test entries
    that the pretrained ``parsed.yaml`` still carries."""

    train: NCoreTrainDatasetConfig | None = Field(default=None, description="Dataset used for training")
    val: NCoreTrainDatasetConfig | None = Field(default=None, description="Dataset used for validation")
    predict: NCoreInstantNuRecDatasetConfig | PMTIndexDatasetConfig | None = Field(
        default=None, description="Dataset to use in prediction mode (PMT index logs: frame_batch_sampler set)"
    )
