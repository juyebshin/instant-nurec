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

import gc
import logging

from dataclasses import replace
from pathlib import Path
from typing import cast

import torch

from torch import nn
from tqdm import tqdm

from instant_nurec.datasets.tracks import CuboidTracks
from instant_nurec.config_schema.instantnurec import GaussiansInstantNuRecSystemConfig
from instant_nurec.datasets.datamodule import InstantNuRecDataModule
from instant_nurec.model.inference import KelvinInferenceModel
from instant_nurec.predict.export_ply import export_ply
from instant_nurec.predict.export_sky import export_sky
from instant_nurec.predict.export_cameras import export_cameras
from instant_nurec.predict import proximity_render
from instant_nurec.predict.export_dynamic import export_dynamic
from instant_nurec.predict.primitive_merge import KelvinPrimitiveMerge
from instant_nurec.predict.render_preview import render_reference_preview
from instant_nurec.predict.render_video import encode_video, render_reference_video
from instant_nurec.primitives.base import BaseInstantNuRecPrimitive
from instant_nurec.primitives.kelvin_primitive import KelvinInstantNuRecPrimitive
from instant_nurec.utils.batch import DataAndRenderingBatch, InstantNuRecDataBatch
from instant_nurec.utils.geometry import tquat_to_se3_matrix
from instant_nurec.utils.misc import unpack_optional
from instant_nurec.utils.types import RigTrajectories


logger = logging.getLogger(__name__)


class GaussiansInstantNuRecSystem(nn.Module):
    """Predict-only system; the predict driver invokes hooks directly."""

    config: GaussiansInstantNuRecSystemConfig
    model: KelvinInferenceModel
    datamodule: InstantNuRecDataModule

    def __init__(self, config, model: KelvinInferenceModel) -> None:
        super().__init__()
        self.out_dir = config.out_dir
        self.run_id = config.run_id
        self.config = config.system
        self.predict_config = config.predict
        self.export_preprocess = config.model.export_preprocess
        self.datamodule = InstantNuRecDataModule(config)
        self.model = model

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(
        self, batch: InstantNuRecDataBatch, own_sensor_idxs: set[int] | None = None, **reconstruct_kwargs
    ) -> list[BaseInstantNuRecPrimitive]:
        cuboid_tracks = None
        if batch.cuboid_tracks is not None:
            cuboid_tracks = [CuboidTracks.Factory.from_pack(ct) for ct in batch.cuboid_tracks]

        batch.context = self.model.prepare_context(batch.context)
        return self.model.reconstruct(batch.context, cuboid_tracks, own_sensor_idxs=own_sensor_idxs,
                                      **reconstruct_kwargs)

    def _own_sensor_idxs(self) -> set[int] | None:
        """Sensor indices of ``primitive_merge.own_camera_ids``; None when that is off or merge is off."""
        merge_config = self.predict_config.primitive_merge
        if not merge_config.enabled or merge_config.own_camera_ids is None:
            return None
        dataset = unpack_optional(self.datamodule.predict_dataset)
        if hasattr(dataset, "all_context_camera_ids"):  # NCore
            sensor_idx = {c.camera_id: c.unique_sensor_idx for c in dataset.all_context_camera_ids}
        else:  # PMT index: sensors numbered by their position in camera_ids
            sensor_idx = {c: i for i, c in enumerate(dataset.config.camera_ids)}
        unknown = [c for c in merge_config.own_camera_ids if c not in sensor_idx]
        if unknown:
            raise ValueError(f"own_camera_ids {unknown} are not context cameras {list(sensor_idx)}")
        return {sensor_idx[c] for c in merge_config.own_camera_ids}

    def predict_step(self, batch: InstantNuRecDataBatch) -> dict[str, list[BaseInstantNuRecPrimitive] | InstantNuRecDataBatch]:
        # In the future maybe rendering data is not required any more for model forwarding.
        batch.maybe_compute_rendering_data(device=self.device)

        _CHUNK_SIZE = 1  # not a config knob; the model expects B=1.
        own_sensor_idxs = self._own_sensor_idxs()
        primitives_list: list[BaseInstantNuRecPrimitive] = []
        proximity = getattr(self.predict_config, "proximity_render", False)
        if proximity and not self.predict_config.primitive_merge.enabled:
            raise ValueError("proximity_render renders the merged scene's frames; it requires primitive_merge")
        proximity_dynamic = getattr(self.predict_config, "proximity_render_dynamic", False)
        if proximity_dynamic and not (proximity and self.predict_config.include_dynamic):
            raise ValueError("proximity_render_dynamic draws the merged dynamic layer in the proximity render; it "
                             "requires proximity_render and include_dynamic")
        own_last_layers, spans_us, centres = [], [], []  # proximity_render only
        coverage_gate = self.predict_config.primitive_merge.enabled and self.predict_config.primitive_merge.coverage_gate

        inner_batch_idx: int = 0
        progress_bar = tqdm(total=len(batch), desc="Predicting in chunks")
        while inner_batch_idx < len(batch):
            batch_chunk = batch[inner_batch_idx : inner_batch_idx + _CHUNK_SIZE]
            primitives_chunk_list = self.forward(
                batch_chunk, own_sensor_idxs, tag_sources=proximity or coverage_gate
            )
            context_rig_list = batch_chunk.context_rig if batch_chunk.context_rig is not None else None
            unpruned = [p.static_layer for p in primitives_chunk_list] if proximity else []
            for i in range(len(primitives_chunk_list)):
                context_rig_i = context_rig_list[i] if context_rig_list is not None else None
                primitives_chunk_list[i] = primitives_chunk_list[i].preprocess_for_export(
                    batch_chunk.context[i], self.export_preprocess, context_rig=context_rig_i
                )
            if proximity:
                if all(layer.presence is not None for layer in unpruned):
                    # presence-split head: its presence copies stand in for the own-last passes
                    threshold = self.export_preprocess.density_prune_threshold
                    own_layers = [proximity_render.presence_copies(layer, threshold) for layer in unpruned]
                else:
                    own_last_list = self.forward(batch_chunk, own_sensor_idxs, own_last=True, tag_sources=True)
                    own_layers = [
                        own.preprocess_for_export(
                            batch_chunk.context[i], self.export_preprocess,
                            context_rig=context_rig_list[i] if context_rig_list is not None else None,
                        ).static_layer
                        for i, own in enumerate(own_last_list)
                    ]
                    del own_last_list
                for i, own in enumerate(own_layers):
                    own_last_layers.append(proximity_render.slim_layer(own, "cpu"))
                    rendering = unpack_optional(unpack_optional(batch_chunk.context[i].rendering).camera)
                    stamps = rendering.timestamps_startend_us_cpu[:, 1]
                    spans_us.append((int(stamps.min()), int(stamps.max())))
                    centres.append(tquat_to_se3_matrix(rendering.poses_tquat_startend[:, 1], unbatch=False)[:, :3, 3]
                                   .float().cpu())
                del own_layers, unpruned
            primitives_list.extend(primitives_chunk_list)
            inner_batch_idx += _CHUNK_SIZE
            progress_bar.update(_CHUNK_SIZE)
        progress_bar.close()

        # Merge the primitives if enabled
        if self.predict_config.primitive_merge.enabled:
            primitive_merge = KelvinPrimitiveMerge(
                self.predict_config.primitive_merge,
                motion_source=self.predict_config.motion_source,
                cuboids_dims_padding=self.model.cuboids_dims_padding,
            )
            renderer = None
            if proximity:
                kelvin_list = cast(list[KelvinInstantNuRecPrimitive], primitives_list)
                _, y_inv_matrices = primitive_merge._merge_affine_matrices([p.affine_matrix for p in kelvin_list])
                chunks = proximity_render.build_proximity_chunks(
                    kelvin_list, own_last_layers, unpack_optional(batch.context_rig), spans_us, centres,
                    y_inv_matrices,
                )
                renderer = proximity_render.ProximityRenderer(chunks, kelvin_list[0].affine_matrix, self.device)
                # the merge never sees the source tags, so its outputs are those of proximity_render off (the
                # coverage gate's merge reads them and drops them)
                primitives_list = [
                    KelvinInstantNuRecPrimitive(
                        static_layer=p.static_layer if coverage_gate else replace(p.static_layer, source_origins=None),
                        dynamic_layers=p.dynamic_layers,
                        sky_cubemap=p.sky_cubemap, sky_cubemap_mask=p.sky_cubemap_mask, affine_matrix=p.affine_matrix,
                    )
                    for p in kelvin_list
                ]
            merged_primitive, batch = primitive_merge.merge_primitives_and_batch(
                primitives_list, batch, own_sensor_idxs
            )
            primitives_list = [merged_primitive]
            if renderer is not None and proximity_dynamic:  # the layers .render.mp4 draws
                renderer.dynamic_layers = cast(KelvinInstantNuRecPrimitive, merged_primitive).dynamic_layers

        # Release memory if possible
        gc.collect()
        torch.cuda.empty_cache()

        outputs = {"primitives": primitives_list, "batch": batch}
        if proximity:
            outputs["proximity"] = renderer
        return outputs

    def on_predict_batch_end(self, outputs, batch) -> None:
        # Ensure outputs are not None and contain the required keys
        assert outputs is not None and "primitives" in outputs and "batch" in outputs

        out_batch: InstantNuRecDataBatch = outputs["batch"]
        primitives_list: list[BaseInstantNuRecPrimitive] = outputs["primitives"]
        n_chunks = len(primitives_list)
        assert len(out_batch) == n_chunks, "batch context length must match number of primitives"

        if out_batch.meta is None or out_batch.context_rig is None:
            return
        proximity_renderer = outputs.get("proximity")

        def export_chunk(
            primitive: BaseInstantNuRecPrimitive,
            context: DataAndRenderingBatch,
            rig: RigTrajectories,
            meta: dict,
            chunk_suffix: str,
        ) -> None:
            path = (
                Path(self.out_dir)
                / self.run_id
                / "ply"
                / meta["sequence_id"]
                / f"{meta['sequence_id']}{chunk_suffix}.ply"
            )
            export_ply(
                primitives=primitive,
                rig_trajectories=rig,
                path=path,
                semantic_class="index_path" in meta,  # PMT index logs: per-Gaussian class for tools/viewer.py
            )
            sidecar_path, preview_path = export_sky(
                cast(KelvinInstantNuRecPrimitive, primitive), rig, path
            )
            n = primitive.static_layer.densities.numel()
            print(f"Wrote 3DGS PLY ({n:,} gaussians): {path.resolve()}", flush=True)
            print(f"Wrote sky sidecar: {sidecar_path.resolve()}", flush=True)
            print(f"Wrote sky preview: {preview_path.resolve()}", flush=True)
            if "index_path" in meta:  # PMT index log: context cameras for tools/viewer.py
                cameras_path = export_cameras(context, rig, meta.get("world_origin"), path)
                print(f"Wrote context cameras: {cameras_path.resolve()}", flush=True)
            if getattr(self.predict_config, "include_dynamic", False):
                dynamic_path = export_dynamic(cast(KelvinInstantNuRecPrimitive, primitive), rig, path)
                dynamic_count = sum(len(layer) for layer in primitive.dynamic_layers)
                print(f"Wrote dynamic sidecar ({dynamic_count:,} gaussians): {dynamic_path.resolve()}", flush=True)

            render_stats = None
            if getattr(self.predict_config, "render_preview", False):
                render_stats = render_reference_preview(
                    cast(KelvinInstantNuRecPrimitive, primitive),
                    context,
                    path.with_suffix(".render.png"),
                )
            video_stats = None
            if getattr(self.predict_config, "render_video", False):
                predict_dataset = self.datamodule.predict_dataset
                if predict_dataset is None:
                    raise RuntimeError("Predict dataset is unavailable while exporting the calibrated video")
                if "index_path" in meta:  # PMT index log
                    full_camera_rig = predict_dataset.load_full_camera_rig(
                        meta["index_path"], rig, camera_id=predict_dataset.config.camera_ids[0],
                        source_resolution=getattr(self.predict_config, "video_source_resolution", False),
                    )
                else:
                    camera_id = predict_dataset.config.context_camera_ids[0]
                    full_camera_rig = predict_dataset.load_full_camera_rig(
                        meta["ncore_json_path"],
                        rig,
                        camera_id=camera_id,
                    )
                video_stats = render_reference_video(
                    cast(KelvinInstantNuRecPrimitive, primitive),
                    full_camera_rig,
                    path.with_suffix(".render.mp4"),
                    frames_dir=path.parent / "images" if getattr(self.predict_config, "save_video_frames", False)
                    else None,
                    opacity_dir=path.parent / "opacity" if getattr(self.predict_config, "save_video_opacity", False)
                    else None,
                )
            if render_stats is not None:
                print(
                    "Wrote sky-composited render "
                    f"(background={render_stats.background_fraction:.1%}, "
                    f"sky contribution={render_stats.sky_contribution_mean:.4f}): "
                    f"{render_stats.path.resolve()}",
                    flush=True,
                )
            if video_stats is not None:
                print(
                    "Wrote calibrated source-trajectory video "
                    f"({video_stats.frame_count:,} frames, {video_stats.fps:.3f} fps, "
                    f"{video_stats.duration_seconds:.2f}s, "
                    f"background={video_stats.background_fraction:.1%}, "
                    f"sky contribution={video_stats.sky_contribution_mean:.4f}): "
                    f"{video_stats.path.resolve()}",
                    flush=True,
                )
                if getattr(self.predict_config, "save_video_frames", False):
                    print(f"Wrote {video_stats.frame_count:,} video frames as PNG: {(path.parent / 'images').resolve()}",
                          flush=True)
                if getattr(self.predict_config, "save_video_opacity", False):
                    print(f"Wrote {video_stats.frame_count:,} opacity frames as PNG: "
                          f"{(path.parent / 'opacity').resolve()}", flush=True)
                if proximity_renderer is not None:
                    proximity_stats = render_reference_video(
                        cast(KelvinInstantNuRecPrimitive, primitive),
                        full_camera_rig,
                        path.with_suffix(".proximity.mp4"),
                        frames_dir=path.parent / "proximity_images"
                        if getattr(self.predict_config, "save_video_frames", False) else None,
                        frame_renderer=proximity_renderer.render,
                    )
                    print(f"Wrote the proximity-render video ({proximity_stats.frame_count:,} frames, static layer and "
                          f"sky only): {proximity_stats.path.resolve()}", flush=True)
                    sidecar = path.with_suffix(".proximity.pt")
                    proximity_renderer.save(sidecar, rig.T_world_base)  # the PLY's frame
                    print(f"Wrote the proximity-render sidecar for tools/viewer.py: {sidecar.resolve()}", flush=True)
                    if proximity_renderer.dynamic_layers is not None:  # proximity_render_dynamic
                        dynamic_stats = render_reference_video(
                            cast(KelvinInstantNuRecPrimitive, primitive),
                            full_camera_rig,
                            path.with_suffix(".proximity_dynamic.mp4"),
                            frames_dir=path.parent / "proximity_dynamic_images"
                            if getattr(self.predict_config, "save_video_frames", False) else None,
                            frame_renderer=proximity_renderer.render_dynamic,
                        )
                        print(f"Wrote the proximity-render video with the dynamic layer "
                              f"({dynamic_stats.frame_count:,} frames): {dynamic_stats.path.resolve()}", flush=True)
                if getattr(self.predict_config, "source_video", False):
                    camera_id = predict_dataset.config.camera_ids[0]
                    stamps = full_camera_rig.rig_trajectories[0].cameras_frame_timestamps_us[camera_id][:, 1]
                    source_resolution = getattr(self.predict_config, "video_source_resolution", False)
                    source_path = path.with_suffix(".source.mp4")
                    n = encode_video(
                        (predict_dataset.load_source_image(meta["index_path"], camera_id, int(t), source_resolution)
                         for t in stamps),
                        width=video_stats.width, height=video_stats.height, fps=video_stats.fps, path=source_path,
                    )
                    print(f"Wrote the source images as a video ({n:,} frames): {source_path.resolve()}", flush=True)

        for chunk_idx in range(n_chunks):
            meta = out_batch.meta[chunk_idx]
            assert "sequence_id" in meta, f"sequence_id key must be provided, only got {meta.keys()}"
            chunk_suffix = "" if self.predict_config.primitive_merge.enabled else f"_chunk{chunk_idx}"
            export_chunk(
                primitives_list[chunk_idx],
                out_batch.context[chunk_idx],
                out_batch.context_rig[chunk_idx],
                meta,
                chunk_suffix,
            )
