# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import math
import os

from pathlib import Path
from typing import Literal

import torch

from pytorch_lightning import LightningModule
from torchmetrics.image import PeakSignalNoiseRatio

from instant_nurec.config_schema.train import TrainingConfig
from instant_nurec.datasets.tracks import CuboidTracks, TrackFlags
from instant_nurec.model.kelvin import KelvinInstantNuRec
from instant_nurec.model.blocks.dav3 import convert_dav3_state_dict
from instant_nurec.primitives.kelvin_primitive import KelvinSemanticClass
from instant_nurec.training.cross_window import invalidate_unobserved, outside_reprojection_loss
from instant_nurec.training.losses import LossReturn, TrainingLosses
from instant_nurec.training.optim import CosineWithWarmupPBScheduler, make_optimizer
from instant_nurec.training.local_render import local_render_loss
from instant_nurec.training.renderer import render_supervision
from instant_nurec.utils.batch import InstantNuRecDataBatch
from instant_nurec.utils.cubemap import unproject_to_sky_cubemap
from instant_nurec.utils.geometry import tquat_to_se3_matrix
from instant_nurec.utils.misc import unpack_optional
from instant_nurec.utils.motion import (
    associate_points_with_cuboid_tracks,
    warp_points_with_cuboid_tracks,
)
from instant_nurec.utils.types import RayFlags


logger = logging.getLogger(__name__)


class BroadcastExceptions:
    """Coordinate rank-local exceptions before DDP synchronization points."""

    def __init__(self, trainer):
        self.trainer = trainer

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        del exc_type, traceback
        failed = self.trainer.strategy.reduce_boolean_decision(exc_value is not None, all=False)
        if failed:
            self.trainer.should_stop = True
            if exc_value is not None:
                return False
            raise RuntimeError(
                f"[rank{self.trainer.global_rank}] aborting training because another rank raised an exception"
            )
        return False


class TrainingSystem(LightningModule):
    """Lightning manual-optimization system for full-model training."""

    automatic_optimization = False

    def __init__(self, config: TrainingConfig):
        super().__init__()
        self.config = config
        self.model = KelvinInstantNuRec(config.model)
        self.loss = TrainingLosses(unpack_optional(config.loss))
        self.optimizer_implementation = "unconfigured"
        self._weights_initialized = False
        self._warned_skipped_losses: set[str] = set()
        self.save_hyperparameters(config.model_dump(mode="json"))

    def setup(self, stage: str) -> None:
        del stage
        # Keep independent state so Lightning can reset/synchronize train and
        # validation metrics with the same lifecycle as the reference system.
        self.train_psnr = PeakSignalNoiseRatio(data_range=1)
        self.validation_psnr = PeakSignalNoiseRatio(data_range=1)

    def configure_optimizers(self):
        parameters = (parameter for parameter in self.model.parameters() if parameter.requires_grad)
        lora = self.config.model.encoder_lora
        if lora is not None and lora.lr_scale != 1.0:  # LoRA factors in their own group at a scaled lr
            named = [(name, p) for name, p in self.model.named_parameters() if p.requires_grad]
            parameters = [
                {"params": [p for name, p in named if ".lora_" not in name]},
                {
                    "params": [p for name, p in named if ".lora_" in name],
                    "lr": self.config.system.optimizer.lr * lora.lr_scale,
                },
            ]
        optimizer, implementation = make_optimizer(parameters, self.config.system.optimizer)
        self.optimizer_implementation = implementation
        scheduler = CosineWithWarmupPBScheduler(optimizer, self.config.system.scheduler)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def on_train_epoch_start(self) -> None:
        """Match the per-rank, per-epoch runtime RNG contract used by reference training."""

        if torch.distributed.is_initialized():
            base_seed = int(os.environ.get("PL_GLOBAL_SEED", 0))
            rank = torch.distributed.get_rank()
            torch.manual_seed(base_seed + self.current_epoch * torch.distributed.get_world_size() + rank)

    @staticmethod
    def _read_raw_state_dict(path: Path) -> dict[str, torch.Tensor]:
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            return load_file(str(path))
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        return checkpoint.get("state_dict", checkpoint)

    @classmethod
    def _read_full_state_dict(cls, path: Path) -> dict[str, torch.Tensor]:
        return {key.removeprefix("model."): value for key, value in cls._read_raw_state_dict(path).items()}

    def _initialize_from_dav3(self, path: Path) -> None:
        source = self._read_raw_state_dict(path)
        encoder_state = convert_dav3_state_dict(
            source,
            patch_embed_name="patch_embed_img",
            backbone_name="vit",
            dpt_reassemble_name=None,
            dpt_depth_head_name=None,
            dpt_rays_head_name=None,
            camera_encoder_name="embed_camera",
        )
        encoder_state.pop("vit.default_global_cls_tokens", None)
        self.model.encoder.load_state_dict(encoder_state, strict=True)

        decoder_state = convert_dav3_state_dict(
            source,
            patch_embed_name=None,
            backbone_name=None,
            dpt_reassemble_name="depth_head.reassemble",
            dpt_depth_head_name="depth_head.fusion_head",
            dpt_rays_head_name=None,
            camera_encoder_name=None,
        )
        context_init = [0.0] * 3 + [0.0, -1.0, 0.0] + [math.nan] * self.model.decoder.n_semantic_classes
        self.model.decoder.context_head.zero_init(context_init)
        # presence split: the selection row starts at zero, so the composite opacity is the presence
        self.model.decoder.gaussians_head.zero_init([math.nan] * 8 + [0.0] * int(self.model.decoder.presence_split))
        current_decoder_state = self.model.decoder.state_dict()
        current_decoder_state.update(decoder_state)
        self.model.decoder.load_state_dict(current_decoder_state, strict=True)
        logger.info("Initialized encoder and depth head from DAv3 checkpoint %s.", path)

    _SEMANTIC_OUT = "decoder.context_head.fusion_head.after_conv.2"
    # New class -> released class whose logit row it starts from: road paint starts as
    # ROAD, curbs / sidewalks / terrain start as OTHERS (where the 5-class head put them).
    _SEMANTIC_WIDEN_FROM = {
        KelvinSemanticClass.LANE: KelvinSemanticClass.ROAD,
        KelvinSemanticClass.CROSSWALK: KelvinSemanticClass.ROAD,
        KelvinSemanticClass.BOUNDARY: KelvinSemanticClass.OTHERS,
    }
    _SEMANTIC_WIDEN_BIAS = -2.0  # new rows start below their source: step-0 argmax is unchanged

    def _widen_semantic_head(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Widen a released 5-class context head (3 RGB + 3 normal + 5 logits) in place."""
        n_new = self.model.decoder.n_semantic_classes
        weight, bias = state_dict[f"{self._SEMANTIC_OUT}.weight"], state_dict[f"{self._SEMANTIC_OUT}.bias"]
        n_old = weight.shape[0] - 6
        if n_old == n_new:
            return
        if (n_old, n_new) != (5, 8):
            raise ValueError(f"Cannot widen a {n_old}-class semantic head to {n_new} classes")
        rows_w, rows_b = [weight], [bias]
        for new in (KelvinSemanticClass.LANE, KelvinSemanticClass.CROSSWALK, KelvinSemanticClass.BOUNDARY):
            src = 6 + int(self._SEMANTIC_WIDEN_FROM[new])
            rows_w.append(weight[src : src + 1])
            rows_b.append(bias[src : src + 1] + self._SEMANTIC_WIDEN_BIAS)
        state_dict[f"{self._SEMANTIC_OUT}.weight"] = torch.cat(rows_w)
        state_dict[f"{self._SEMANTIC_OUT}.bias"] = torch.cat(rows_b)
        logger.info("Widened the semantic head from %d to %d classes.", n_old, n_new)

    _GAUSSIAN_OUT = "decoder.gaussians_head.fusion_head.after_conv.2"

    def _widen_gaussians_head(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Add the presence split's selection row (zero weight and bias) to a released 8-row Gaussian head in
        place, so the composite opacity starts equal to the released opacity (``opacity_and_presence``)."""
        if not self.model.decoder.presence_split:
            return
        weight, bias = state_dict[f"{self._GAUSSIAN_OUT}.weight"], state_dict[f"{self._GAUSSIAN_OUT}.bias"]
        if weight.shape[0] == 9:
            return
        if weight.shape[0] != 8:
            raise ValueError(f"Cannot add a selection row to a {weight.shape[0]}-row Gaussian head")
        state_dict[f"{self._GAUSSIAN_OUT}.weight"] = torch.cat([weight, torch.zeros_like(weight[:1])])
        state_dict[f"{self._GAUSSIAN_OUT}.bias"] = torch.cat([bias, torch.zeros_like(bias[:1])])
        logger.info("Added the presence split's zero selection row to the Gaussian head.")

    def initialize_weights(self) -> None:
        paths = self.config.model.init_weights_paths
        if not paths:
            logger.warning("No initialization checkpoint configured; training starts from random weights.")
            if self.model.post_processing is not None:
                self.model.post_processing.zero_init()
            self._weights_initialized = True
            return
        full_key = next((key for key in ("full", "tokengs") if key in paths), None)
        if full_key is not None:
            state_dict = self._read_full_state_dict(Path(paths[full_key]))
            keep_heads = self.config.model.init_full_keep_heads
            if keep_heads:
                self._widen_semantic_head(state_dict)
                self._widen_gaussians_head(state_dict)
            else:
                # The reference recipe reinitializes the dense Gaussian head for full-model
                # and current-format TokenGS initialization, in either phase.
                state_dict = {
                    key: value for key, value in state_dict.items() if not key.startswith("decoder.gaussians_head.")
                }
            incompatible = self.model.load_state_dict(state_dict, strict=False)
            logger.info(
                "Initialized full model from %s (%d missing, %d unexpected keys).",
                paths[full_key],
                len(incompatible.missing_keys),
                len(incompatible.unexpected_keys),
            )
            if keep_heads:
                logger.info("Missing keys: %s", sorted(incompatible.missing_keys))
                logger.info("Unexpected keys: %s", sorted(incompatible.unexpected_keys))
                self._weights_initialized = True
                return
        else:
            unsupported = set(paths) - {"dav3"}
            if unsupported:
                raise ValueError(f"Unsupported component initialization keys: {sorted(unsupported)}")
            if "dav3" not in paths:
                raise ValueError("Component initialization requires init_weights_paths.dav3")
            self._initialize_from_dav3(Path(paths["dav3"]))
        if self.model.post_processing is not None:
            self.model.post_processing.zero_init()
        self._weights_initialized = True

    def on_fit_start(self) -> None:
        # Lightning's sanity validation runs before ``on_train_start``.  Fresh
        # phase-one and phase-two weights must therefore be initialized here,
        # while restored runs keep the state loaded from their checkpoint.
        if not self._weights_initialized and not self.trainer.ckpt_path:
            self.initialize_weights()

    def on_train_batch_start(self, batch: InstantNuRecDataBatch, batch_idx: int) -> None:
        del batch, batch_idx
        self.model.update_step_train_batch_start(self.global_step)

    @staticmethod
    def _prepare_sky_reference(pack, supervision) -> None:
        camera = unpack_optional(supervision.data.camera)
        rendering = unpack_optional(unpack_optional(supervision.rendering).camera)
        if camera.labels.rgb is None or camera.labels.flags is None:
            return
        feature_mask = camera.labels.get_mask_flags_none(RayFlags.INVALID) & camera.labels.get_mask_flags_all(
            RayFlags.SKY_SEMANTIC
        )
        reference, mask = unproject_to_sky_cubemap(
            unpack_optional(pack.predicted_sky_cubemap).shape[1],
            tquat_to_se3_matrix(rendering.poses_tquat_startend[:, 1], unbatch=False)[:, :3, :3],
            rendering.sensor_model_parameters,
            camera.labels.rgb,
            feature_mask,
        )
        pack.reference_sky_cubemap = reference
        pack.reference_sky_cubemap_mask = mask

    def _prepare_motion_reference(self, pack, context, tracks: CuboidTracks | None) -> None:
        if tracks is None or not pack.motion_supervisions:
            pack.motion_supervisions = []
            return
        camera = unpack_optional(context.data.camera)
        rendering = unpack_optional(unpack_optional(context.rendering).camera)
        if camera.labels.metric_distance is None:
            pack.motion_supervisions = []
            return
        dynamic = CuboidTracks.Ops.subset_from_mask(tracks, tracks.tracks_flags & TrackFlags.DYNAMIC != 0)
        points = rendering.rays[..., :3] + camera.labels.metric_distance * rendering.rays[..., 3:]
        for motion in pack.motion_supervisions:
            tracks_idx = associate_points_with_cuboid_tracks(
                points=points,
                points_timestamps_us=motion.source_timestamps_us,
                points_dynamic_mask=None,
                cuboid_tracks=dynamic,
                cuboids_dims_padding=self.model.cuboids_dims_padding,
            )
            _, warped = warp_points_with_cuboid_tracks(
                points=points,
                source_timestamps_us=motion.source_timestamps_us,
                target_timestamps_us_list=[motion.target_timestamps_us],
                cuboid_tracks=dynamic,
                tracks_idx=tracks_idx,
            )
            motion.reference_flow = warped[0] - points

    @staticmethod
    def _render_psnr_inputs(
        render_output, supervision, frames: list[int] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if render_output is None or supervision is None or supervision.data.camera is None:
            return None
        labels = supervision.data.camera.labels
        if labels.rgb is None:
            return None
        rgb_ray_mask = (
            labels.get_mask_flags_all(RayFlags.RGB_LABEL) & labels.get_mask_flags_none(RayFlags.INVALID)
        ).squeeze(-1)
        if frames is not None:  # only these supervision frames
            rgb_ray_mask = rgb_ray_mask & torch.isin(
                torch.arange(len(rgb_ray_mask), device=rgb_ray_mask.device),
                torch.as_tensor(frames, device=rgb_ray_mask.device),
            )[:, None, None]
        return render_output.rgb[rgb_ray_mask], labels.rgb[rgb_ray_mask]

    def _log_psnr(
        self,
        predicted_rgbs: list[torch.Tensor],
        ground_truth_rgbs: list[torch.Tensor],
        mode: Literal["train", "val"],
    ) -> None:
        if predicted_rgbs and ground_truth_rgbs:
            psnr_metric = self.train_psnr if mode == "train" else self.validation_psnr
            psnr_metric(torch.cat(predicted_rgbs, dim=0), torch.cat(ground_truth_rgbs, dim=0))
            self.log(f"{mode}/psnr", psnr_metric, prog_bar=True)
        elif mode == "val":
            # Phase one does not render. Match the reference increasing placeholder
            # so val/psnr remains available to ModelCheckpoint.
            self.log("val/psnr", 0.1 * self.current_epoch, prog_bar=True)

    def forward_losses(self, batch: InstantNuRecDataBatch, mode: Literal["train", "val"]) -> LossReturn:
        batch.maybe_compute_rendering_data(device=self.device)
        tracks = (
            [CuboidTracks.Factory.from_pack(pack) for pack in batch.cuboid_tracks]
            if batch.cuboid_tracks is not None
            else None
        )
        batch.context = self.model.prepare_context(batch.context)
        primitives, packs = self.model.reconstruct_with_supervision(batch.context, tracks)
        per_item = []
        component_values: dict[str, list[torch.Tensor]] = {}
        skipped: list[str] = []
        predicted_rgbs: list[torch.Tensor] = []
        ground_truth_rgbs: list[torch.Tensor] = []
        for index, (primitive, pack, context) in enumerate(zip(primitives, packs, batch.context)):
            supervision = batch.supervision[index] if batch.supervision is not None else None
            if supervision is not None:
                self._prepare_sky_reference(pack, supervision)
            self._prepare_motion_reference(pack, context, tracks[index] if tracks is not None else None)
            render_output = None
            inside = None  # supervision frames that count toward {mode}/psnr (None: all)
            extra: dict[str, torch.Tensor] = {}
            loss_config = self.loss.config
            if self.global_step >= self.config.system.enable_render_global_step:
                if supervision is None:
                    raise RuntimeError("Render-stage training requires independently sampled supervision frames")
                outside = batch.meta[index].get("outside_frames", []) if batch.meta is not None else []
                render_output = render_supervision(primitive, supervision, static_only_frames=set(outside))
                if loss_config.outside_reprojection > 0:
                    # before invalidate_unobserved, whose INVALID flags would hide the floaters this loss is for
                    value, fractions = (None, {}) if not outside else outside_reprojection_loss(
                        render_output, supervision, context, outside,
                        pixels=loss_config.outside_reprojection_pixels,
                        rel_tol=loss_config.outside_reprojection_rel_tol,
                        abs_tol_m=loss_config.outside_reprojection_abs_tol_m,
                        distance_min_m=loss_config.distance_min_m,
                        max_distance_m=loss_config.render_distance_max_m,
                        min_opacity=loss_config.outside_reprojection_min_opacity,
                    )
                    for name, fraction in fractions.items():
                        self.log(f"{mode}/outside_reproj_{name}_frac", fraction, on_step=True, sync_dist=False)
                    if value is not None:
                        extra["outside_reprojection"] = value
                    else:
                        skipped.append("outside_reprojection")
                if outside:  # cross-window supervision (PMTIndexDatasetConfig.outside_supervision)
                    kept = invalidate_unobserved(render_output, supervision, context, outside)
                    self.log(f"{mode}/outside_kept_frac", kept, on_step=True, sync_dist=False)
                    with torch.no_grad():
                        outside_inputs = self._render_psnr_inputs(render_output, supervision, outside)
                        if outside_inputs is not None and len(outside_inputs[0]):
                            mse = torch.mean((outside_inputs[0] - outside_inputs[1]) ** 2)
                            self.log(f"{mode}/outside_psnr", -10 * torch.log10(mse), on_step=True, sync_dist=False)
                    inside = [f for f in range(len(supervision.data.camera.meta)) if f not in set(outside)]
                if loss_config.render_local > 0:  # presence-split head only (TrainingConfig validates)
                    generator = torch.Generator().manual_seed(int(self.global_step) * 1009 + index)
                    value = local_render_loss(
                        primitive, supervision, render_output, self.loss,
                        frames=inside if inside is not None else range(len(supervision.data.camera.meta)),
                        n_frames=loss_config.render_local_frames, band_m=loss_config.render_local_band_m,
                        generator=generator,
                    )
                    if value is not None:
                        extra["render_local"] = value
                    else:
                        skipped.append("render_local")
            with torch.no_grad():
                psnr_inputs = self._render_psnr_inputs(render_output, supervision, inside)
                if psnr_inputs is not None:
                    predicted_rgb, ground_truth_rgb = psnr_inputs
                    predicted_rgbs.append(predicted_rgb)
                    ground_truth_rgbs.append(ground_truth_rgb)
            result = self.loss(pack, context, render_output, supervision, extra_values=extra)
            per_item.append(result.total_value)
            skipped.extend(result.skipped)
            for name, value in result.values.items():
                component_values.setdefault(name, []).append(value)
        self._log_psnr(predicted_rgbs, ground_truth_rgbs, mode)
        # Official aggregation is a mean over batch elements, not a sum.
        total = torch.stack(per_item).mean()
        skipped_names = set(skipped)
        new_skips = skipped_names - self._warned_skipped_losses
        if new_skips:
            logger.warning(
                "Skipping training losses with unavailable labels/predictions: %s",
                ", ".join(sorted(new_skips)),
            )
            self._warned_skipped_losses.update(new_skips)
        return LossReturn(
            total_value=total,
            values={name: torch.stack(values).mean() for name, values in component_values.items()},
            skipped=tuple(sorted(skipped_names)),
        )

    def training_step(self, batch: InstantNuRecDataBatch, batch_idx: int):
        # Forward failures are reduced across ranks before any rank enters the
        # gradient-synchronizing manual_backward barrier.
        with BroadcastExceptions(self.trainer):
            optimizer = self.optimizers(use_pl_optimizer=True)
            optimizer.zero_grad()
            result = self.forward_losses(batch, "train")

        with BroadcastExceptions(self.trainer):
            self.manual_backward(result.total_value)
            raw_optimizer = optimizer.optimizer
            if any(parameter.grad is not None for group in raw_optimizer.param_groups for parameter in group["params"]):
                optimizer.step()
            scheduler = self.lr_schedulers()
            if isinstance(scheduler, CosineWithWarmupPBScheduler):
                scheduler.set_progress(
                    self.current_epoch,
                    self.config.system.max_epochs,
                    batch_idx,
                    int(self.trainer.num_training_batches),
                )
                scheduler.step()
            self.log("train/loss", result.total_value, prog_bar=True, on_step=True, sync_dist=False)
            for name, value in result.values.items():
                self.log(f"train/{name}", value, on_step=True, sync_dist=False)
            self.log("train/lr", raw_optimizer.param_groups[0]["lr"], on_step=True)
        return result.total_value.detach()

    def validation_step(self, batch: InstantNuRecDataBatch, batch_idx: int):
        del batch_idx
        result = self.forward_losses(batch, "val")
        self.log("val/loss", result.total_value, prog_bar=True, on_epoch=True, sync_dist=True)
        return result.total_value

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["training_contract"] = {
            "reference_profile": self.config.reference_profile,
            "phase": self.config.phase,
            "optimizer_implementation": self.optimizer_implementation,
            "world_size": self.trainer.world_size,
        }
