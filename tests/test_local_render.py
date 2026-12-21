"""Per-view render loss (training/local_render.py, TrainingLossConfig.render_local): copy selection, gradient routing
to the presence only, the composite-opacity gate, and the config guard."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from instant_nurec.config_schema.train import TrainingConfig
from instant_nurec.primitives.kelvin_primitive import KelvinStaticLayer
from instant_nurec.training.local_render import gated_flags, has_rgb_pixels, local_copies, presence_layer
from instant_nurec.utils.batch import CameraFrameLabels
from instant_nurec.utils.types import RayFlags


def _layer(origins):
    n = len(origins)
    return KelvinStaticLayer(
        positions=torch.randn(n, 3, requires_grad=True), rotations=torch.randn(n, 4, requires_grad=True),
        scales=torch.rand(n, 3, requires_grad=True), densities=torch.rand(n, 1, requires_grad=True),
        rgb=torch.rand(n, 3, requires_grad=True), presence=torch.rand(n, 1, requires_grad=True),
        source_origins=torch.as_tensor(origins, dtype=torch.float32),
    )


def test_local_copies_keep_the_nearest_source_band():
    layer = _layer([[0.0, 0, 2], [0, 0, 3.4], [0, 0, 3.6], [0, 0, -2.5], [0, 0, 10]])
    keep = local_copies(layer, torch.zeros(3), band_m=1.5)  # nearest source 2 m away: keep <= 3.5 m
    assert keep.tolist() == [True, True, False, True, False]


def test_presence_layer_sends_gradient_to_the_presence_only():
    layer = _layer([[0.0, 0, 1]] * 6)
    keep = torch.tensor([True, False, True, True, False, True])
    local = presence_layer(layer, keep)
    assert torch.equal(local.densities, layer.presence[keep])
    loss = sum(getattr(local, name).sum() for name in ("positions", "rotations", "scales", "rgb", "densities"))
    loss.backward()
    assert layer.presence.grad is not None and torch.all(layer.presence.grad[keep] == 1)
    assert all(getattr(layer, name).grad is None for name in ("positions", "rotations", "scales", "rgb", "densities"))


def test_gate_ignores_transparent_non_sky_pixels_on_a_copy():
    sky, rgb = int(RayFlags.SKY_SEMANTIC), int(RayFlags.RGB_LABEL)
    flags = torch.tensor([[rgb, rgb | sky], [rgb, rgb | sky]], dtype=torch.int32).reshape(1, 2, 2, 1)
    before = flags.clone()
    opacity = torch.tensor([[0.9, 0.1], [0.2, 0.8]]).reshape(2, 2, 1)
    out = gated_flags(flags, opacity)
    invalid = (out & int(RayFlags.INVALID)) != 0
    assert invalid.reshape(2, 2).tolist() == [[False, False], [True, False]]  # only the transparent non-sky pixel
    assert torch.equal(flags, before)


def test_a_frame_the_gate_empties_is_skipped():
    """An outside frame (invalidate_unobserved) or a gated frame can keep no rgb pixel; the rgb term's mean over none
    is NaN, so local_render_loss skips such a frame."""
    rgb, invalid, sky = int(RayFlags.RGB_LABEL), int(RayFlags.INVALID), int(RayFlags.SKY_SEMANTIC)
    flags = torch.full((1, 2, 2, 1), rgb | invalid, dtype=torch.int32)
    assert not has_rgb_pixels(CameraFrameLabels(flags=flags))
    flags[0, 1, 1, 0] = rgb | sky
    assert has_rgb_pixels(CameraFrameLabels(flags=flags))
    empty = gated_flags(torch.full((1, 2, 2, 1), rgb, dtype=torch.int32), torch.zeros(2, 2, 1))
    assert not has_rgb_pixels(CameraFrameLabels(flags=empty))  # all transparent, no sky


def test_local_render_loss_returns_none_when_every_frame_is_empty():
    """Every picked frame has no rgb-scored pixel: no frame is rendered and the loss is None (skipped), not NaN."""
    from instant_nurec.primitives.kelvin_primitive import KelvinInstantNuRecPrimitive
    from instant_nurec.training.local_render import local_render_loss
    from instant_nurec.training.renderer import RenderOutput
    from instant_nurec.utils.batch import (
        DataAndRenderingBatch,
        DataBatch,
        FrameMeta,
        RenderingBatch,
        RenderingData,
    )

    n, h, w = 3, 4, 5
    flags = torch.full((n, h, w, 1), int(RayFlags.RGB_LABEL), dtype=torch.int32)
    flags[0] |= int(RayFlags.INVALID)  # e.g. an outside frame after invalidate_unobserved
    labels = CameraFrameLabels(rgb=torch.zeros(n, h, w, 3), flags=flags)
    camera = DataBatch.Camera(meta=[FrameMeta(unique_sensor_idx=0, unique_frame_idx=i) for i in range(n)],
                              labels=labels)
    rendering = RenderingData(
        rays=torch.zeros(n, h, w, 6), sensor_model_parameters=[None] * n, poses_tquat_startend=torch.zeros(n, 2, 7),
        timestamps_startend_us=torch.zeros(n, 2, dtype=torch.int64),
        timestamps_startend_us_cpu=torch.zeros(n, 2, dtype=torch.int64),
    )
    supervision = DataAndRenderingBatch(data=DataBatch(camera=camera), rendering=RenderingBatch(camera=rendering))
    # frames 1 and 2 are transparent in the composite and not sky, so the gate leaves them nothing either
    composite = RenderOutput(rgb=torch.zeros(n, h, w, 3), opacity=torch.zeros(n, h, w, 1),
                             distance=torch.zeros(n, h, w, 1), sky_rgb=torch.zeros(n, h, w, 3))
    primitive = KelvinInstantNuRecPrimitive(static_layer=_layer([[0.0, 0, 1]] * 4), dynamic_layers=[],
                                            sky_cubemap=torch.zeros(6, 2, 2, 3), affine_matrix=torch.zeros(1, 3, 4))
    losses = SimpleNamespace(config=SimpleNamespace(rgb=1.0, lpips=0.0, distance=0.0, background=0.0))
    assert local_render_loss(primitive, supervision, composite, losses, frames=[0, 1, 2], n_frames=8,
                             band_m=1.5) is None


def _reproj_config():
    path = Path("configs/training/pmt_openscene_full_sweeps_pamv_front3_lora_r128_outside_reproj.yaml")
    return {k: v for k, v in yaml.safe_load(path.read_text()).items() if not k.startswith("_")}


def test_render_local_requires_the_presence_split():
    raw = _reproj_config()
    raw["loss"]["render_local"] = 1.0
    with pytest.raises(ValueError, match="presence_split"):
        TrainingConfig.model_validate(raw)
    raw["model"]["decoder"]["presence_split"] = True
    config = TrainingConfig.model_validate(raw)
    assert config.loss.render_local == 1.0 and config.loss.render_local_frames == 8
    assert config.loss.render_local_band_m == 1.5
