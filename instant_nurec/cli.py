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

"""Standalone argparse CLI.

``--ncore-path`` accepts either a single ``.json`` ncorev4 sequence
metadata file (NuRec-aligned) or a ``.lst`` manifest listing one JSON
path per line (each absolute or relative-to-the-LST-file's directory).

``--index-path`` (this branch) instead takes PseudoMapTrainer index pickles
(AV2 / nuScenes / Waymo / OpenScene logs, ``PMTIndexDataset``), each log
chunked and exported as an NCore sequence is. ``--checkpoint`` runs a
fine-tune's weights instead of the released ones.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

from instant_nurec.pretrained import (
    DEFAULT_MODEL_VARIANT,
    MODEL_VARIANTS,
    get_model_profile,
)

_DEFAULT_MAX_CHUNKS = 8
_DEFAULT_N_GAUSSIANS = 2_000_000


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="instant_nurec",
        description="Standalone Kelvin predict-mode CLI.",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_VARIANTS,
        default=DEFAULT_MODEL_VARIANT,
        help=(
            "Released model profile. pa-front uses one 784x448 camera with 18 frames; "
            "pa-multiview uses three 504x280 cameras with 18 frames each by default; "
            "pq-front uses the selective point-query decoder with 18 front-camera "
            "frames; pq-multiview (this branch) runs the pq-front weights on 1, 3 or 5 "
            "784x448 cameras with 18 frames each. "
            f"Default: {DEFAULT_MODEL_VARIANT}."
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--ncore-path",
        type=Path,
        help=(
            "ncorev4 input. Either a single sequence ``.json`` (NuRec-aligned) "
            "or a ``.lst`` manifest with one JSON path per line "
            "(absolute or relative-to-the-LST-file's directory; "
            "``#``-prefixed and blank lines skipped)."
        ),
    )
    source.add_argument(
        "--index-path",
        type=Path,
        action="append",
        help=(
            "PseudoMapTrainer index input instead of NCore (AV2 / nuScenes / Waymo / OpenScene): a log's "
            "``.pkl`` or a directory of them; repeatable. Context cameras default to all of the index's "
            "cameras in its order (the fine-tune's order; any count). OpenScene boxes become cuboid tracks."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Weights to run instead of the released ones: a weights-only .pth or a fine-tune's Lightning "
            ".ckpt (e.g. checkpoints/training/<run>/checkpoints/last.ckpt). The semantic head width "
            "(5 or 8) is read from the weights."
        ),
    )
    parser.add_argument(
        "--n-frames",
        type=int,
        default=None,
        help=(
            "--index-path only: frames per camera per chunk (default: the profile's, 18). The PMT "
            "fine-tunes trained with 8."
        ),
    )
    parser.add_argument(
        "--max-frame-gap-us",
        type=int,
        default=750_000,
        help=(
            "--index-path only: max gap between a chunk's frames (default 750000, as NCore predict). "
            "The PMT fine-tunes trained with 500000."
        ),
    )
    parser.add_argument(
        "--chunk-overlap-frames",
        type=int,
        default=0,
        help=(
            "Frames per camera shared by consecutive chunks (default 0: non-overlapping chunks, the "
            "released behaviour). Must be below the chunk's frame count. With --merge, every chunk boundary "
            "is then reconstructed up close by both neighbouring chunks."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for PLY and sky-output bundles.",
    )
    parser.add_argument(
        "--include-dynamic",
        action="store_true",
        help="Retain dynamic Gaussians and write .dynamic.npz motion keyframes.",
    )
    parser.add_argument(
        "--motion-source",
        choices=("tracks", "learned"),
        default="tracks",
        help="Dynamic motion source: NCore cuboid tracks (default) or learned motion. Learned requires --include-dynamic.",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help=(
            "If set, merge per-chunk primitives into a single "
            "frustum-ownership PLY per sequence and run kl-optimal "
            "voxelization (target count controlled by --n-gaussians). "
            "Default (flag absent) writes per-chunk PLYs and skips "
            "voxelization entirely."
        ),
    )
    parser.add_argument(
        "--n-gaussians",
        type=int,
        default=_DEFAULT_N_GAUSSIANS,
        help=(
            f"Target number of static Gaussians after kl-optimal voxelization "
            f"(default: {_DEFAULT_N_GAUSSIANS}). The voxel size is searched "
            f"iteratively via bracketed binary search (starting at 0.1) until "
            f"the count lands in [0.9 * target, target]. Only consulted when "
            f"--merge is set (voxelization is bundled with merge); must be > 0."
        ),
    )
    parser.add_argument(
        "--own-camera-id",
        dest="own_camera_ids",
        metavar="CAMERA_ID",
        type=str,
        action="append",
        default=None,
        help=(
            "With --merge: keep only the static Gaussians of these context cameras (repeat the flag once per "
            "camera) and let only their frusta decide chunk ownership. Every context camera still enters the "
            "model. If omitted, all context cameras' Gaussians are kept and all of them own (released behaviour)."
        ),
    )
    parser.add_argument(
        "--camera-id",
        dest="camera_ids",
        metavar="CAMERA_ID",
        type=str,
        action="append",
        default=None,
        help=(
            "Override a profile's ncorev4 context camera. Repeat the flag to "
            "provide multiple cameras in canonical order. The selected profile "
            "validates its camera contract. pq-front is fixed to "
            "camera_front_wide_120fov; pq-multiview takes 1, 3 or 5. If omitted, the profile's default camera "
            "set is used."
        ),
    )
    parser.add_argument(
        "--track-label-source",
        choices=["AUTOLABEL", "EXTERNAL", "GT_SYNTHETIC", "GT_ANNOTATION"],
        default="AUTOLABEL",
        help=(
            "NCore cuboid-track label source used for dynamic-object matching. "
            "Default: AUTOLABEL."
        ),
    )
    parser.add_argument(
        "--accumulate-dynamic",
        action="store_true",
        help=(
            "With --merge and --include-dynamic: every box instance's dynamic Gaussians from all frames are moved into "
            "each frame of the first context camera within the instance's life, by its box poses (--motion-source "
            "tracks) or by a rigid motion integrated from its Gaussians' learned motion (--motion-source learned; the "
            "boxes then only group the Gaussians). Needs cuboid tracks (an --index-path log with boxes)."
        ),
    )
    parser.add_argument(
        "--accumulate-voxel-m",
        type=float,
        default=0.05,
        help="With --accumulate-dynamic: voxel edge (m) of each instance's merge in its own frame (default 0.05; "
        "0 keeps every Gaussian).",
    )
    parser.add_argument(
        "--keep-parked-unmerged",
        action="store_true",
        help=(
            "With --merge: the static Gaussians inside parked boxes (cuboid tracks not DYNAMIC in any chunk, grown by "
            "the model's cuboid padding) skip the voxel merge and stay at full resolution; --n-gaussians then applies "
            "to the rest. Needs cuboid tracks (an --index-path log with boxes)."
        ),
    )
    parser.add_argument(
        "--recolor-static",
        action="store_true",
        help=(
            "With --merge: map each chunk's static Gaussian colours into the reference chunk's colour space with the "
            "same per-chunk affine (Y_i^-1) the merge already applies to the dynamic layers and the sky. Off by "
            "default (released behaviour: static colours stay as each chunk predicted them)."
        ),
    )
    parser.add_argument(
        "--merge-coverage-gate",
        action="store_true",
        help=(
            "With --merge: merge chunks in time order and drop a chunk's static Gaussians where the scene kept so far "
            "already renders its context frames well (opacity >= 0.5 and mean abs RGB error <= 0.1 per 16 px cell; "
            "PrimitiveMergeConfig.coverage_*), in place of frustum ownership. ReMemSplat's spatial memory as an "
            "untrained hard mask (instant_nurec/predict/coverage_gate.py). Off by default (released behaviour)."
        ),
    )
    parser.add_argument(
        "--merge-sky-observed",
        action="store_true",
        help=(
            "With --merge: each texel of the merged sky cubemap averages only the chunks that observed sky there "
            "(PrimitiveMergeConfig.sky_merge_observed); texels no chunk observed keep the released rule. Off by "
            "default (released behaviour: every chunk's sky weighted by its feathered mask + 0.01)."
        ),
    )
    parser.add_argument(
        "--merge-sky-carve",
        action="store_true",
        help=(
            "With --merge: drop static Gaussians that project onto open sky in context frames of other chunks "
            "(PrimitiveMergeConfig.sky_carve*, instant_nurec/predict/sky_carve.py). Off by default (released "
            "behaviour)."
        ),
    )
    parser.add_argument(
        "--merge-sky-carve-min-distance",
        type=float,
        default=0.0,
        metavar="M",
        help=(
            "With --merge-sky-carve: a context frame votes only for Gaussians at least M metres from its camera "
            "(PrimitiveMergeConfig.sky_carve_min_distance_m). Default 0: every distance votes."
        ),
    )
    parser.add_argument(
        "--merge-sky-carve-frame-stride",
        type=int,
        default=1,
        metavar="N",
        help=(
            "With --merge-sky-carve: only every N-th context frame of a chunk votes "
            "(PrimitiveMergeConfig.sky_carve_frame_stride). Default 1: every frame. The merge diagnostic measured 2."
        ),
    )
    parser.add_argument(
        "--merge-sky-carve-keep-surface-votes",
        type=int,
        default=0,
        metavar="N",
        help=(
            "With --merge-sky-carve: keep a Gaussian that at least N voting frames of other chunks see as a surface "
            "at its distance, whatever its open-sky votes (PrimitiveMergeConfig.sky_carve_keep_surface_votes). "
            "Default 0: off."
        ),
    )
    parser.add_argument(
        "--cuboid-padding",
        metavar=("X", "Y", "Z"),
        type=float,
        nargs=3,
        default=[1.0, 1.0, 1.0],
        help=(
            "Padding in meters added to cuboid-track dimensions along x, y, z "
            "during dynamic-object matching. Default: 1 1 1."
        ),
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=_DEFAULT_MAX_CHUNKS,
        help=(
            f"Maximum number of time-chunks processed per clip "
            f"(default: {_DEFAULT_MAX_CHUNKS}). One chunk spans up to 13.5 s. "
            f"Longer clips are "
            f"truncated and a WARNING is logged naming the dropped chunk "
            f"count and the --max-chunks value needed to cover the full clip."
        ),
    )
    parser.add_argument(
        "--render-preview",
        action="store_true",
        help=(
            "Render the first context frame of each output chunk as a PNG, "
            "using its calibrated NCore F-theta model and rolling-shutter poses and "
            "compositing the observation-derived sky behind the Gaussians. "
            "Install with `uv sync --extra render` first."
        ),
    )
    parser.add_argument(
        "--render-video",
        action="store_true",
        help=(
            "Render every original frame from the first context camera as an H.264 MP4, "
            "using the source F-theta calibration, exposure trajectory, and sky. Requires "
            "one resolved sequence, --merge, enough --max-chunks for full coverage, "
            "`uv sync --extra render`, and ffmpeg with libx264. With --index-path, a log that "
            "--max-chunks truncates renders only the frames of the reconstructed chunks."
        ),
    )
    parser.add_argument(
        "--save-video-frames",
        action="store_true",
        help="With --render-video, also write every video frame as a lossless PNG to images/ next to the MP4, "
        "named by its source timestamp (<t_us>.png).",
    )
    parser.add_argument(
        "--save-video-opacity",
        action="store_true",
        help="With --render-video, also write every video frame's rendered Gaussian opacity (before the sky "
        "composite) as an 8-bit grayscale PNG (255 = opaque) to opacity/ next to the MP4, named as "
        "--save-video-frames.",
    )
    parser.add_argument(
        "--video-source-resolution",
        action="store_true",
        help="With --render-video and --index-path, render the video (and --save-video-frames) on the index's "
        "own pinhole camera, e.g. OpenScene's 1920x1080 (the raw image undistorted, as the model's input before "
        "its crop and resize), instead of the model's input size.",
    )
    parser.add_argument(
        "--proximity-render",
        action="store_true",
        help="With --render-video, also render <seq>.proximity.mp4 (and proximity_images/ with --save-video-frames): "
        "each frame drawn from the copies made nearest its camera, plus every chunk's own-last copies (one extra "
        "model pass per frame position per chunk). Static layer and sky only. The other outputs do not change.",
    )
    parser.add_argument(
        "--proximity-render-dynamic",
        action="store_true",
        help="With --proximity-render and --include-dynamic, also render <seq>.proximity_dynamic.mp4 (and "
        "proximity_dynamic_images/ with --save-video-frames): the proximity render with the merged dynamic layer "
        "drawn as in <seq>.render.mp4, in front of or behind the static colour per pixel by expected ray distance. "
        "The other outputs do not change.",
    )
    parser.add_argument(
        "--source-video",
        action="store_true",
        help="With --render-video and --index-path, also write the camera's source images as <seq>.source.mp4 "
        "beside the render: the same frames, fps and camera (undistorted; at the model's input size, or the "
        "index's own with --video-source-resolution).",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="INFO",
        help="Logging level forwarded to logging.basicConfig.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper()))

    if args.motion_source == "learned" and not args.include_dynamic:
        parser.error("--motion-source learned requires --include-dynamic")

    if args.video_source_resolution and not (args.render_video and args.index_path is not None):
        parser.error("--video-source-resolution requires --render-video and --index-path")
    if args.source_video and not (args.render_video and args.index_path is not None):
        parser.error("--source-video requires --render-video and --index-path")
    if args.proximity_render and not args.render_video:
        parser.error("--proximity-render requires --render-video")
    if args.proximity_render_dynamic and not (args.proximity_render and args.include_dynamic):
        parser.error("--proximity-render-dynamic requires --proximity-render and --include-dynamic")
    if args.save_video_frames and not args.render_video:
        parser.error("--save-video-frames requires --render-video")
    if args.save_video_opacity and not args.render_video:
        parser.error("--save-video-opacity requires --render-video")
    if args.own_camera_ids is not None and not args.merge:
        parser.error("--own-camera-id requires --merge")
    if args.render_video and not args.merge:
        parser.error("--render-video requires --merge so one complete scene is rendered")
    if args.accumulate_dynamic and not (args.merge and args.include_dynamic):
        parser.error("--accumulate-dynamic requires --merge and --include-dynamic")
    if args.accumulate_voxel_m < 0:
        parser.error("--accumulate-voxel-m must not be negative")
    if args.keep_parked_unmerged and not args.merge:
        parser.error("--keep-parked-unmerged requires --merge")
    if args.recolor_static and not args.merge:
        parser.error("--recolor-static requires --merge")
    if args.merge_coverage_gate and not args.merge:
        parser.error("--merge-coverage-gate requires --merge")
    for flag in ("merge_sky_observed", "merge_sky_carve"):
        if getattr(args, flag) and not args.merge:
            parser.error(f"--{flag.replace('_', '-')} requires --merge")
    if args.merge_sky_carve_min_distance != 0.0 and not args.merge_sky_carve:
        parser.error("--merge-sky-carve-min-distance requires --merge-sky-carve")
    if args.merge_sky_carve_min_distance < 0:
        parser.error("--merge-sky-carve-min-distance must not be negative")
    if args.merge_sky_carve_frame_stride != 1 and not args.merge_sky_carve:
        parser.error("--merge-sky-carve-frame-stride requires --merge-sky-carve")
    if args.merge_sky_carve_frame_stride < 1:
        parser.error("--merge-sky-carve-frame-stride must be at least 1")
    if args.merge_sky_carve_keep_surface_votes != 0 and not args.merge_sky_carve:
        parser.error("--merge-sky-carve-keep-surface-votes requires --merge-sky-carve")
    if args.merge_sky_carve_keep_surface_votes < 0:
        parser.error("--merge-sky-carve-keep-surface-votes must not be negative")
    if args.max_chunks <= 0:
        parser.error("--max-chunks must be greater than zero")
    if args.chunk_overlap_frames < 0:
        parser.error("--chunk-overlap-frames must not be negative")
    if args.index_path is None and (args.n_frames is not None or args.max_frame_gap_us != 750_000):
        parser.error("--n-frames / --max-frame-gap-us apply to --index-path input only")

    if args.render_preview or args.render_video:
        from instant_nurec.predict.render_preview import require_gsplat

        try:
            require_gsplat()
        except RuntimeError as exc:
            parser.error(str(exc))

    if args.render_video:
        from instant_nurec.predict.render_video import require_ffmpeg

        try:
            require_ffmpeg()
        except RuntimeError as exc:
            parser.error(str(exc))

    # Lazy imports keep argparse-only invocations (e.g. --help) cheap.
    from instant_nurec.config_schema.dataset import (
        AdaptiveSequentialFrameBatchSamplerConfig,
        NCoreInstantNuRecCuboidTracksParamsConfig,
        NCoreInstantNuRecDatasetConfig,
        InstantNuRecSplitsConfig,
    )
    from instant_nurec.config_schema.instantnurec import (
        GaussiansInstantNuRecSystemConfig,
        InstantNuRecConfig,
    )
    from instant_nurec.config_schema.models import (
        KelvinDPTDecoderConfig,
        KelvinModelConfig,
        KelvinPointQueryCADecoderConfig,
    )
    from instant_nurec.config_schema.predict import PredictConfig, PrimitiveMergeConfig
    from instant_nurec.ncore_input import resolve_ncore_paths
    from instant_nurec.predict.run import run_predict

    profile = get_model_profile(args.model)
    if args.index_path is not None:
        return _main_index(args, parser, profile)
    if args.chunk_overlap_frames >= profile.n_frames_per_sample:
        parser.error(f"--chunk-overlap-frames must be below the {profile.n_frames_per_sample} frames per chunk")

    json_paths = resolve_ncore_paths(args.ncore_path)
    if args.render_video and len(json_paths) != 1:
        parser.error(
            "--render-video currently requires exactly one resolved NCore sequence "
            "so all requested chunks are merged into one complete scene"
        )
    camera_ids = list(args.camera_ids or profile.context_camera_ids)
    allowed_camera_counts = profile.supported_camera_counts
    if len(camera_ids) not in allowed_camera_counts:
        counts = ", ".join(str(count) for count in allowed_camera_counts)
        raise ValueError(
            f"{args.model} expects {counts} context camera(s); got {len(camera_ids)}. "
            "Repeat --camera-id once per camera."
        )

    decoder_config = (
        KelvinPointQueryCADecoderConfig(motion_depth=profile.motion_depth)
        if profile.decoder_kind == "point-query"
        else KelvinDPTDecoderConfig(motion_depth=profile.motion_depth)
    )

    config = InstantNuRecConfig(
        out_dir=str(args.output_dir),
        release_profile=args.model,
        system=(
            GaussiansInstantNuRecSystemConfig(predict_batch_size=args.max_chunks)
            if args.render_video
            else GaussiansInstantNuRecSystemConfig()
        ),
        model=KelvinModelConfig(
            decoder=decoder_config,
            track_padding_m=args.cuboid_padding,
        ),
        dataset=InstantNuRecSplitsConfig(
            predict=NCoreInstantNuRecDatasetConfig(
                ncore_json_paths=[str(p) for p in json_paths],
                camera_subsampler={
                    "frame_width": profile.frame_width,
                    "frame_height": profile.frame_height,
                },
                context_camera_ids=camera_ids,
                supervision_camera_ids=camera_ids,
                cuboid_tracks_params=NCoreInstantNuRecCuboidTracksParamsConfig(
                    track_label_source=args.track_label_source,
                ),
                frame_batch_sampler=AdaptiveSequentialFrameBatchSamplerConfig(
                    n_frames_per_sample=profile.n_frames_per_sample,
                    n_samples_per_sequence=args.max_chunks,
                    chunk_overlap_frames=args.chunk_overlap_frames,
                ),
            ),
        ),
        predict=PredictConfig(
            include_dynamic=args.include_dynamic,
            motion_source=args.motion_source,
            primitive_merge=PrimitiveMergeConfig(
                enabled=args.merge,
                enable_voxelization=args.merge,
                target_n_gaussians=args.n_gaussians,
                own_camera_ids=args.own_camera_ids,
                accumulate_dynamic=args.accumulate_dynamic,
                accumulate_voxel_size_m=args.accumulate_voxel_m,
                keep_parked_unmerged=args.keep_parked_unmerged,
                recolor_static_layer=args.recolor_static,
                coverage_gate=args.merge_coverage_gate,
                sky_merge_observed=args.merge_sky_observed,
                sky_carve=args.merge_sky_carve,
                sky_carve_min_distance_m=args.merge_sky_carve_min_distance,
                sky_carve_frame_stride=args.merge_sky_carve_frame_stride,
                sky_carve_keep_surface_votes=args.merge_sky_carve_keep_surface_votes,
            ),
            render_preview=args.render_preview,
            render_video=args.render_video,
            save_video_frames=args.save_video_frames,
            proximity_render=args.proximity_render,
            proximity_render_dynamic=args.proximity_render_dynamic,
            save_video_opacity=args.save_video_opacity,
            checkpoint_path=str(args.checkpoint) if args.checkpoint is not None else None,
        ),
    )
    run_predict(config)
    _print_next(args)
    return 0


def _main_index(args: argparse.Namespace, parser: argparse.ArgumentParser, profile) -> int:
    """``--index-path``: PMT index logs through the same predict, merge and export path as NCore sequences."""
    import pickle

    from instant_nurec.config_schema.dataset import (
        AdaptiveSequentialFrameBatchSamplerConfig,
        InstantNuRecSplitsConfig,
        NCoreInstantNuRecCuboidTracksParamsConfig,
        PMTIndexDatasetConfig,
    )
    from instant_nurec.config_schema.instantnurec import GaussiansInstantNuRecSystemConfig, InstantNuRecConfig
    from instant_nurec.config_schema.models import (
        KelvinDPTDecoderConfig,
        KelvinModelConfig,
        KelvinPointQueryCADecoderConfig,
    )
    from instant_nurec.config_schema.predict import PredictConfig, PrimitiveMergeConfig
    from instant_nurec.predict.run import run_predict

    index_paths: list[Path] = []
    for path in args.index_path:
        found = sorted(path.glob("*.pkl")) if path.is_dir() else [path]
        if not found or not all(p.is_file() for p in found):
            parser.error(f"--index-path {path}: no index pickle")
        index_paths.extend(found)
    if args.render_video and len(index_paths) != 1:
        parser.error("--render-video currently requires exactly one index log")
    with open(index_paths[0], "rb") as f:
        first = pickle.load(f)
    camera_ids = list(args.camera_ids or first["cameras"])
    for flag, on in (
        ("--accumulate-dynamic", args.accumulate_dynamic), ("--keep-parked-unmerged", args.keep_parked_unmerged)
    ):
        if on and "tracks" not in first:
            parser.error(f"{flag} needs boxes: {index_paths[0]} has no 'tracks'")
    # reconstruct() ignores tracks for learned motion; --accumulate-dynamic still groups the Gaussians by box and
    # --keep-parked-unmerged reads the parked ones
    tracks = "tracks" in first and (
        args.motion_source != "learned" or args.accumulate_dynamic or args.keep_parked_unmerged
    )
    n_frames = args.n_frames or profile.n_frames_per_sample
    if args.chunk_overlap_frames >= n_frames:
        parser.error(f"--chunk-overlap-frames must be below the {n_frames} frames per chunk")
    logging.getLogger(__name__).info(
        "%d index log(s), cameras %s, %d frames per camera per chunk, gap <= %d us",
        len(index_paths), camera_ids, n_frames, args.max_frame_gap_us,
    )
    config = InstantNuRecConfig(
        out_dir=str(args.output_dir),
        release_profile=args.model,
        # one batch = every chunk of one log, so --merge always merges a whole log
        system=GaussiansInstantNuRecSystemConfig(predict_batch_size=args.max_chunks),
        model=KelvinModelConfig(
            decoder=(
                KelvinPointQueryCADecoderConfig(motion_depth=profile.motion_depth)
                if profile.decoder_kind == "point-query"
                else KelvinDPTDecoderConfig(motion_depth=profile.motion_depth)
            ),
            track_padding_m=args.cuboid_padding,
        ),
        dataset=InstantNuRecSplitsConfig(
            predict=PMTIndexDatasetConfig(
                index_paths=[str(p) for p in index_paths],
                camera_ids=camera_ids,
                camera_subsampler={"frame_width": profile.frame_width, "frame_height": profile.frame_height},
                n_frames_per_sample=n_frames,
                context_requires_depth=False,  # images only: every frame is a context candidate
                depth=False,
                semantic_segmentation=False,
                cuboid_tracks=NCoreInstantNuRecCuboidTracksParamsConfig() if tracks else None,
                # a box that moves in any chunk is dynamic in all (track motion only)
                track_dynamic_any_chunk=tracks and args.motion_source != "learned",
                frame_batch_sampler=AdaptiveSequentialFrameBatchSamplerConfig(
                    n_frames_per_sample=n_frames,
                    n_samples_per_sequence=args.max_chunks,
                    max_frame_gap_timestamp_us=args.max_frame_gap_us,
                    chunk_overlap_frames=args.chunk_overlap_frames,
                ),
            ),
        ),
        predict=PredictConfig(
            include_dynamic=args.include_dynamic,
            motion_source=args.motion_source,
            primitive_merge=PrimitiveMergeConfig(
                enabled=args.merge,
                enable_voxelization=args.merge,
                target_n_gaussians=args.n_gaussians,
                own_camera_ids=args.own_camera_ids,
                accumulate_dynamic=args.accumulate_dynamic,
                accumulate_voxel_size_m=args.accumulate_voxel_m,
                keep_parked_unmerged=args.keep_parked_unmerged,
                recolor_static_layer=args.recolor_static,
                coverage_gate=args.merge_coverage_gate,
                sky_merge_observed=args.merge_sky_observed,
                sky_carve=args.merge_sky_carve,
                sky_carve_min_distance_m=args.merge_sky_carve_min_distance,
                sky_carve_frame_stride=args.merge_sky_carve_frame_stride,
                sky_carve_keep_surface_votes=args.merge_sky_carve_keep_surface_votes,
            ),
            render_preview=args.render_preview,
            render_video=args.render_video,
            save_video_frames=args.save_video_frames,
            proximity_render=args.proximity_render,
            proximity_render_dynamic=args.proximity_render_dynamic,
            save_video_opacity=args.save_video_opacity,
            video_source_resolution=args.video_source_resolution,
            source_video=args.source_video,
            checkpoint_path=str(args.checkpoint) if args.checkpoint is not None else None,
        ),
    )
    run_predict(config)
    _print_next(args)
    return 0


def _print_next(args: argparse.Namespace) -> None:
    if args.merge:
        print(
            "Next: refine into USDZ with NuRec — "
            "https://docs.nvidia.com/nurec/nurec/reconstruct-av-scene.html",
            flush=True,
        )
    else:
        print(
            "Next: view your 3DGS PLY with SuperSplat "
            "(https://playcanvas.com/supersplat/editor) "
            "or ply_viewer (NuRec container).",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())
