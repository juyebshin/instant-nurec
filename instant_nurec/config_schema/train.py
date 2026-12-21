# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os

from pathlib import Path
from typing import Literal

import shortuuid

from instant_nurec.config_schema.base_schema import BaseConfigSchema, Field
from instant_nurec.config_schema.dataset import InstantNuRecSplitsConfig
from instant_nurec.config_schema.models import KelvinModelConfig


class TrainingOptimizerConfig(BaseConfigSchema):
    lr: float = Field(default=1.0e-4, gt=0)
    eps: float = Field(default=1.0e-15, gt=0)
    betas: tuple[float, float] = Field(default=(0.9, 0.99))
    weight_decay: float = Field(default=0.0, ge=0)
    implementation: Literal["auto", "apex-fused-adam", "torch-adam"] = "auto"


class TrainingSchedulerConfig(BaseConfigSchema):
    warmup_factor: float = Field(default=0.01, gt=0, le=1)
    warmup_steps: int = Field(default=100, ge=1)
    cosine_factor: float = Field(default=0.0333, gt=0, le=1)
    cosine_factor_progress: float = Field(default=1.0, gt=0, le=1)


class TrainingLoggerConfig(BaseConfigSchema):
    """Experiment logger settings for standalone training."""

    name: Literal["csv", "wandb"] = "csv"
    project: str = "instant-nurec"
    entity: str = ""
    run_name: str | None = None
    group: str = ""
    tags: list[str] = Field(default_factory=list)
    job_type: str = ""
    offline: bool = False
    log_model: bool = False


class TrainingSystemConfig(BaseConfigSchema):
    max_epochs: int = Field(default=40, ge=1)
    train_batch_size: int = Field(default=2, ge=1)
    val_batch_size: int = Field(default=2, ge=1)
    train_num_workers: int = Field(default=6, ge=0)
    val_num_workers: int = Field(default=4, ge=0)
    precision: Literal["bf16-mixed", "32-true"] = "bf16-mixed"
    accelerator: Literal["auto", "cpu", "gpu"] = "auto"
    devices: int | str = "auto"
    num_nodes: int = Field(default=1, ge=1)
    strategy: str = "auto"
    deterministic: bool | Literal["warn"] = Field(
        default="warn",
        description=(
            "Lightning deterministic policy. 'warn' preserves deterministic dataset sampling "
            "while permitting CUDA bicubic backward, which has no deterministic implementation."
        ),
    )
    enable_render_global_step: int = Field(default=1_000_000, ge=0)
    limit_train_batches: int | float | None = None
    limit_val_batches: int | float | None = None
    log_every_n_steps: int = Field(default=10, ge=1)
    save_every_n_train_steps: int | None = Field(default=None, ge=1)
    save_on_preemption: bool = Field(
        default=True,
        description="Atomically save checkpoints/last.ckpt and exit when SIGUSR1 is received.",
    )
    checkpoint_monitor: str = "val/psnr"
    checkpoint_mode: Literal["min", "max"] = "max"
    save_top_k: int = Field(default=2, ge=0)
    optimizer: TrainingOptimizerConfig = Field(default_factory=TrainingOptimizerConfig)
    scheduler: TrainingSchedulerConfig = Field(default_factory=TrainingSchedulerConfig)


class TrainingLossConfig(BaseConfigSchema):
    primitive_sky_cubemap: float = Field(default=1.0, ge=0)
    primitive_rgb: float = Field(default=0.1, ge=0)
    primitive_distance: float = Field(default=1.0, ge=0)
    primitive_distance_gradient: float = Field(default=1.0, ge=0)
    primitive_semantics: float = Field(default=0.01, ge=0)
    primitive_normal: float = Field(default=0.2, ge=0)
    primitive_velocity: float = Field(default=1.0, ge=0)
    rgb: float = Field(default=0.0, ge=0)
    lpips: float = Field(default=0.0, ge=0)
    distance: float = Field(default=0.0, ge=0)
    background: float = Field(default=0.0, ge=0)
    # Score the background loss only on pixels with a semantic mask (VALID_SEMANTIC). Needed when a
    # dataset lacks masks (e.g. Waymo in the PMT mixture before its M2F masks): else its sky is foreground.
    background_requires_semantics: bool = False
    distance_min_m: float = Field(default=0.1, gt=0)
    primitive_distance_max_m: float = Field(default=300.0, gt=0)
    primitive_distance_gradient_max_m: float = Field(default=50.0, gt=0)
    render_distance_max_m: float = Field(default=50.0, gt=0)
    # Reprojection loss on outside supervision frames (PMTIndexDatasetConfig.outside_supervision; 0 = off):
    # rendered depth of random hit pixels, unprojected and checked against the context frames' depth labels
    # (training/cross_window.py::outside_reprojection_loss). Hinge on inverse distance for points in front of the
    # label in >= 2 context views (floaters in observed free space; sky = unbounded free space, only where the
    # context has sky masks), L1 on inverse distance near labels < render_distance_max_m, nothing behind; ego /
    # MOVABLE pixels ignored; weighted by opacity. Render pixels on a depth edge (3x3 ratio > 1.1 among hit pixels)
    # are not sampled, which also drops road beyond ~30 m. Vote: >= 2 front views and >= 30% of front + near views
    # (fixed). Needs outside_supervision. Not in render_phase(): off unless set.
    outside_reprojection: float = Field(default=0.0, ge=0)
    outside_reprojection_pixels: int = Field(default=4096, ge=1)  # random hit pixels per outside frame
    outside_reprojection_rel_tol: float = Field(default=0.05, ge=0)
    outside_reprojection_abs_tol_m: float = Field(default=0.5, ge=0)
    outside_reprojection_min_opacity: float = Field(default=0.1, ge=0.1, lt=1)  # below: 1/opacity^2 gradients
    # Per-view render loss for a presence-split head (model.decoder.presence_split; 0 = off;
    # training/local_render.py): render_local_frames supervision frames per item are re-rendered from the static
    # copies whose source camera is within the nearest source distance + render_local_band_m of the frame's camera,
    # with the presence as opacity and every other Gaussian field, the dynamic layers, sky and affine detached, so
    # only the presence learns to cover its own viewpoint. Scored by the render losses (rgb, lpips, distance,
    # background at their weights) on pixels the composite render marks opaque (> 0.5) or labels sky.
    render_local: float = Field(default=0.0, ge=0)
    render_local_frames: int = Field(default=8, ge=1)
    render_local_band_m: float = Field(default=1.5, gt=0)

    @classmethod
    def context_phase(cls) -> "TrainingLossConfig":
        return cls()

    @classmethod
    def render_phase(cls) -> "TrainingLossConfig":
        return cls(
            primitive_sky_cubemap=0.01,
            primitive_rgb=0.01,
            primitive_distance=1.0,
            primitive_distance_gradient=0.01,
            primitive_semantics=0.01,
            primitive_normal=0.2,
            primitive_velocity=1.0,
            rgb=1.0,
            lpips=0.2,
            distance=0.1,
            background=2.0,
        )


class TrainingConfig(BaseConfigSchema):
    """Standalone full-model training configuration."""

    seed: int = 38
    out_dir: Path
    run_id: str = Field(default_factory=shortuuid.uuid)
    phase: Literal["context", "render"] = "context"
    reference_profile: str = "full-model-front-v1"
    dataset: InstantNuRecSplitsConfig
    model: KelvinModelConfig = Field(default_factory=KelvinModelConfig)
    system: TrainingSystemConfig = Field(default_factory=TrainingSystemConfig)
    logger: TrainingLoggerConfig = Field(default_factory=TrainingLoggerConfig)
    loss: TrainingLossConfig | None = None
    resume_from_checkpoint: Path | None = None

    def model_post_init(self, __context) -> None:
        if (environment_run_id := os.environ.get("INSTANT_NUREC_RUN_ID")) is not None:
            self.run_id = environment_run_id
        if self.dataset.train is None:
            raise ValueError("dataset.train is required")
        if self.phase == "render":
            self.system.enable_render_global_step = 0
            if self.loss is None:
                self.loss = TrainingLossConfig.render_phase()
            if self.system.strategy == "auto":
                self.system.strategy = "ddp_find_unused_parameters_true"
        elif self.loss is None:
            self.loss = TrainingLossConfig.context_phase()
        if self.loss.render_local > 0 and not getattr(self.model.decoder, "presence_split", False):
            raise ValueError("loss.render_local trains the presence channel; it needs model.decoder.presence_split")
        if self.loss.outside_reprojection > 0 and getattr(self.dataset.train, "outside_supervision", None) is None:
            raise ValueError("loss.outside_reprojection needs dataset.train.outside_supervision (its outside frames)")
        if self.model.decoder.name == "point-query-ca-decoder" and not (
            "full" in self.model.init_weights_paths and self.model.init_full_keep_heads
        ):
            raise ValueError(
                "a point-query decoder trains from a full point-query checkpoint with init_full_keep_heads: the DAv3 "
                "init and the Gaussian-head reinit (training/system.py::initialize_weights) handle the dense head only"
            )
