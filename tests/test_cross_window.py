# SPDX-License-Identifier: Apache-2.0
"""Cross-window supervision (PMTIndexDatasetConfig.outside_supervision): frame sampling, box masks, observed space."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from instant_nurec.config_schema.dataset import OutsideSupervisionConfig
from instant_nurec.config_schema.train import TrainingLossConfig
from instant_nurec.datasets.pmt_index import PMTIndexDataset, box_mask, interpolate_box, pinhole_parameters
from instant_nurec.training.cross_window import (
    BEHIND,
    EXCLUDED,
    FRONT,
    NEAR,
    UNPROJECTABLE,
    observed_space_mask,
    outside_reprojection_loss,
    reprojection_loss_per_point,
)
from instant_nurec.training.losses import TrainingLosses
from instant_nurec.training.renderer import RenderOutput
from instant_nurec.utils.types import RayFlags
from ncore.sensors import CameraModel


K = np.array([[200.0, 0, 160.0], [0, 200.0, 120.0], [0, 0, 1]])
WH = (320, 240)


def _translation(x: float, y: float, z: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


def test_interpolate_box_lerps_inside_the_annotations_and_reports_speed() -> None:
    ts = np.array([0, 500_000, 1_000_000])
    poses = np.stack([_translation(0, 0, 0), _translation(1, 0, 0), _translation(1, 0, 0)])

    T, speed = interpolate_box(ts, poses, 250_000)
    np.testing.assert_allclose(T[:3, 3], (0.5, 0, 0))
    assert speed == pytest.approx(2.0)  # 1 m in 0.5 s
    assert interpolate_box(ts, poses, 750_000)[1] == pytest.approx(0.0)
    assert interpolate_box(ts, poses, 1_000_001) is None and interpolate_box(ts, poses, -1) is None


def test_box_mask_covers_the_projected_box_and_clips_at_the_near_plane() -> None:
    dims = np.array([2.0, 2.0, 2.0])
    ahead = box_mask(_translation(0, 0, 10), dims, K, WH)  # spans z 9..11: x in +-1 m -> +-200/9..200/11 px
    ys, xs = np.nonzero(ahead)
    assert xs.min() == pytest.approx(160 - 200 / 9, abs=1) and xs.max() == pytest.approx(160 + 200 / 9, abs=1)
    assert ys.min() == pytest.approx(120 - 200 / 9, abs=1) and ys.max() == pytest.approx(120 + 200 / 9, abs=1)

    assert box_mask(_translation(0, 0, -10), dims, K, WH).sum() == 0  # behind the camera
    straddling = box_mask(_translation(0, 0, 0.5), dims, K, WH)  # z -0.5..1.5: fills the view
    assert straddling.mean() > 0.95


def _camera(distance: float) -> tuple[CameraModel, torch.Tensor, torch.Tensor]:
    model = CameraModel.from_parameters(pinhole_parameters(K, WH))
    return model, torch.eye(4), torch.full((WH[1], WH[0]), distance)


def test_observed_space_keeps_free_space_and_surface_and_drops_occluded_or_unseen_points() -> None:
    points = torch.tensor([
        [0.0, 0.0, 5.0],    # in front of the observed surface (10 m): free space a floater would occupy
        [0.0, 0.0, 10.4],   # on it, within 5% + 0.5 m
        [0.0, 0.0, 12.0],   # behind it: never observed
        [100.0, 0.0, 5.0],  # outside the frame
        [0.0, 0.0, -5.0],   # behind the camera
    ])
    seen = observed_space_mask(points, [_camera(10.0)])
    assert seen.tolist() == [True, True, False, False, False]
    # sky / no label (0): the camera looked through there, so anything in it is observed free space
    assert observed_space_mask(points[2:3], [_camera(0.0)]).tolist() == [True]
    # a second camera that sees the occluded point
    second = (*_camera(20.0)[:1], torch.eye(4), torch.full((WH[1], WH[0]), 20.0))
    assert observed_space_mask(points[2:3], [_camera(10.0), second]).tolist() == [True]


def test_sample_outside_draws_depthless_frames_in_the_offset_band_on_either_side() -> None:
    t = np.arange(0, 20_000_000, 100_000)  # 10 Hz for 20 s; depth on every 5th (2 Hz keyframes)
    frames = [{"t_us": int(x), "depth": "d.png" if k % 5 == 0 else None} for k, x in enumerate(t)]
    index = {"frames": {"CAM": frames}}
    context = {"CAM": [50, 55, 60, 65]}  # keyframes 5.0 .. 6.5 s
    cfg = OutsideSupervisionConfig(frames_per_camera=2, offset_min_us=250_000, offset_max_us=2_500_000)
    fake = SimpleNamespace(config=SimpleNamespace(outside_supervision=cfg, camera_ids=["CAM"]))
    sides = set()
    for seed in range(50):
        picked = PMTIndexDataset._sample_outside(fake, index, context, np.random.default_rng(seed))["CAM"]
        assert len(picked) == 2 and len(set(picked)) == 2
        for i in picked:
            f = frames[i]
            assert f["depth"] is None
            gap = 5_000_000 - f["t_us"] if f["t_us"] < 5_000_000 else f["t_us"] - 6_500_000
            assert 250_000 <= gap <= 2_500_000
            sides.add(f["t_us"] < 5_000_000)
    assert sides == {True, False}

    # a window at the log's start has only the later side; a log with no band at all gives no frames
    early = PMTIndexDataset._sample_outside(fake, index, {"CAM": [0, 5]}, np.random.default_rng(0))["CAM"]
    assert all(frames[i]["t_us"] > 500_000 for i in early)
    short = {"frames": {"CAM": frames[50:66]}}
    assert PMTIndexDataset._sample_outside(fake, short, {"CAM": [0, 5, 10, 15]}, np.random.default_rng(0))["CAM"] == []


def _frame(label, sky=None, ignore=None, T=None):
    label = torch.as_tensor(label, dtype=torch.float32)
    if label.dim() == 0:
        label = torch.full((WH[1], WH[0]), float(label))
    model = CameraModel.from_parameters(pinhole_parameters(K, WH), device="cpu")
    sky = torch.zeros_like(label, dtype=torch.bool) if sky is None else sky
    ignore = torch.zeros_like(label, dtype=torch.bool) if ignore is None else ignore
    return model, torch.eye(4) if T is None else T, label, sky, ignore


def _point(t: float, x: float = 0.0):
    t = torch.tensor(t, requires_grad=True)
    return t, torch.stack([torch.tensor(x), torch.tensor(0.0), t])[None]


def _thr_inv(L: float) -> float:
    return 1 / (L * 0.95 - 0.5)  # default rel_tol 0.05, abs_tol_m 0.5


SKY = torch.ones(WH[1], WH[0], dtype=torch.bool)


def test_reprojection_floater_seen_in_front_by_two_views_is_pushed_back() -> None:
    t, points = _point(5.0)
    loss, has_term, cat = reprojection_loss_per_point(points, [_frame(10.0), _frame(10.0)])
    assert cat.tolist() == [FRONT] and has_term.tolist() == [True]
    assert loss.item() == pytest.approx(1 / 5 - _thr_inv(10.0), rel=1e-5)
    loss.sum().backward()
    assert t.grad < 0  # descending the loss increases the distance
    # one lone front view is not enough (a single bad label must not carve a real surface)
    _, has_term, cat = reprojection_loss_per_point(points, [_frame(10.0)])
    assert cat.tolist() == [EXCLUDED] and has_term.tolist() == [False]


def test_reprojection_front_hinge_is_continuous_at_its_threshold() -> None:
    _, points = _point(8.999)  # threshold for L = 10: 9.0 m
    loss, _, cat = reprojection_loss_per_point(points, [_frame(10.0)] * 2, rel_tol=0.05, abs_tol_m=0.5)
    assert cat.tolist() == [FRONT] and 0 < loss.item() < 1e-4


def test_reprojection_surface_point_is_near_and_behind_point_is_ignored() -> None:
    _, on = _point(10.0)
    loss, _, cat = reprojection_loss_per_point(on, [_frame(10.0)])
    assert cat.tolist() == [NEAR] and loss.item() < 1e-8
    _, off = _point(10.3)  # within 5% + 0.5 m: pulled to the label
    loss, _, cat = reprojection_loss_per_point(off, [_frame(10.0)])
    assert cat.tolist() == [NEAR] and loss.item() == pytest.approx(1 / 10 - 1 / 10.3, rel=1e-4)
    _, behind = _point(12.0)
    loss, has_term, cat = reprojection_loss_per_point(behind, [_frame(10.0)])
    assert cat.tolist() == [BEHIND] and has_term.tolist() == [False] and loss.item() == 0
    _, far = _point(60.0)  # labels beyond max_distance_m give no near term
    _, has_term, _ = reprojection_loss_per_point(far, [_frame(60.0)], max_distance_m=50.0)
    assert has_term.tolist() == [False]


def test_reprojection_ignored_and_unlabelled_pixels_are_excluded_with_a_2px_margin() -> None:
    _, points = _point(5.0)
    _, has_term, cat = reprojection_loss_per_point(points, [_frame(0.0)] * 2)  # no depth and not sky: unknown
    assert cat.tolist() == [EXCLUDED] and has_term.tolist() == [False]
    ignore = torch.zeros(WH[1], WH[0], dtype=torch.bool)
    ignore[120, 162] = True  # the point projects to (160, 120): 2 px away
    _, has_term, _ = reprojection_loss_per_point(points, [_frame(10.0, ignore=ignore)] * 2)
    assert has_term.tolist() == [False]
    ignore[120, 162], ignore[120, 163] = False, True  # 3 px away: used
    _, has_term, _ = reprojection_loss_per_point(points, [_frame(10.0, ignore=ignore)] * 2)
    assert has_term.tolist() == [True]


def test_reprojection_sky_is_unbounded_free_space_away_from_its_rim() -> None:
    t, points = _point(5.0)
    loss, _, cat = reprojection_loss_per_point(points, [_frame(0.0, sky=SKY)] * 2)
    assert cat.tolist() == [FRONT] and loss.item() == pytest.approx(1 / 5)
    loss.sum().backward()
    assert t.grad < 0
    _, far = _point(200.0)
    loss, _, cat = reprojection_loss_per_point(far, [_frame(0.0, sky=SKY)] * 2)
    assert cat.tolist() == [FRONT] and loss.item() == pytest.approx(1 / 200)
    rim = SKY.clone()
    rim[:, :159] = False  # sky starts 1 px left of the point's column 160: within the eroded rim
    label = torch.where(rim, 0.0, 30.0)
    _, has_term, _ = reprojection_loss_per_point(points, [_frame(label, sky=rim)] * 2)
    assert has_term.tolist() == [False]


def test_reprojection_depth_edge_does_not_call_the_far_side_a_floater() -> None:
    label = torch.full((WH[1], WH[0]), 20.0)
    label[:, :160] = 5.0  # left half near, right half far; the edge is between columns 159 and 160
    _, points = _point(10.0, x=0.03)  # column 160 (160 + 200 * 0.03 / 10 = 160.6), next to the 5 m side
    # Lmin = 5 there: not front (it would be against 20 m), not near 20, not behind
    _, has_term, cat = reprojection_loss_per_point(points, [_frame(label)] * 2)
    assert cat.tolist() == [EXCLUDED] and has_term.tolist() == [False]


def test_reprojection_front_vote_against_near_views() -> None:
    _, points = _point(5.0)
    # 2 front of 3 views: floater, loss = mean of the front terms only
    loss, _, cat = reprojection_loss_per_point(points, [_frame(10.0), _frame(10.0), _frame(5.0)])
    assert cat.tolist() == [FRONT] and loss.item() == pytest.approx(1 / 5 - _thr_inv(10.0), rel=1e-5)
    # 2 front of 8 views (25% < 30%): treated as a surface point, near terms only (0 here)
    loss, _, cat = reprojection_loss_per_point(points, [_frame(10.0)] * 2 + [_frame(5.0)] * 6)
    assert cat.tolist() == [NEAR] and loss.item() < 1e-8
    # a behind view adds nothing
    loss, _, cat = reprojection_loss_per_point(points, [_frame(10.0)] * 2 + [_frame(4.0)])
    assert cat.tolist() == [FRONT] and loss.item() == pytest.approx(1 / 5 - _thr_inv(10.0), rel=1e-5)


def test_reprojection_uses_the_frame_pose_and_handles_many_points() -> None:
    # camera 10 m along world +x, looking down world -x (camera z -> world -x, camera x -> world z)
    T = torch.tensor([[0.0, 0, -1, 10], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]])
    points = torch.tensor([
        [5.0, 0.0, 0.0],   # 5 m in front of it: floater vs a 10 m label
        [0.0, 0.0, 0.0],   # 10 m: on the surface
        [20.0, 0.0, 0.0],  # behind the camera
        [-2.0, 0.0, 0.0],  # 12 m: behind the surface
    ], requires_grad=True)
    loss, has_term, cat = reprojection_loss_per_point(points, [_frame(10.0, T=T)] * 2)
    assert cat.tolist() == [FRONT, NEAR, UNPROJECTABLE, BEHIND]
    assert has_term.tolist() == [True, True, False, False]
    assert loss[0].item() == pytest.approx(1 / 5 - _thr_inv(10.0), rel=1e-5)
    loss.sum().backward()
    assert points.grad[0, 0] > 0  # a descent step lowers x: away from the camera at x = 10


def _render_inputs(expected_m: float, opacity: float, label_m: float, n_ctx: int = 2):
    """A supervision frame and n_ctx context frames sharing one identity pinhole camera; label_m everywhere."""
    H, W = WH[1], WH[0]
    ident = torch.tensor([0, 0, 0, 0, 0, 0, 1.0])
    ctx = SimpleNamespace(
        rendering=SimpleNamespace(camera=SimpleNamespace(
            sensor_model_parameters=[pinhole_parameters(K, WH)] * n_ctx,
            poses_tquat_startend=torch.stack([ident, ident])[None].repeat(n_ctx, 1, 1), b=n_ctx)),
        data=SimpleNamespace(camera=SimpleNamespace(labels=SimpleNamespace(
            metric_distance=torch.full((n_ctx, H, W, 1), label_m),
            flags=torch.zeros((n_ctx, H, W, 1), dtype=torch.int32)))),
    )
    ys, xs = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")
    d = torch.stack([(xs - 160) / 200, (ys - 120) / 200, torch.ones_like(xs)], -1)
    rays = torch.cat([torch.zeros_like(d), d / d.norm(dim=-1, keepdim=True)], -1)[None]
    sup_flags = torch.zeros((1, H, W, 1), dtype=torch.int32)
    sup = SimpleNamespace(rendering=SimpleNamespace(camera=SimpleNamespace(rays=rays)),
                          data=SimpleNamespace(camera=SimpleNamespace(labels=SimpleNamespace(flags=sup_flags))))
    op = torch.full((1, H, W, 1), opacity, requires_grad=True)
    dist = torch.full((1, H, W, 1), opacity * expected_m).requires_grad_(True)
    return RenderOutput(rgb=None, opacity=op, distance=dist, sky_rgb=None), sup, ctx


def test_outside_reprojection_loss_end_to_end_reaches_distance_and_opacity() -> None:
    out, sup, ctx = _render_inputs(expected_m=5.0, opacity=0.9, label_m=10.0)
    value, fractions = outside_reprojection_loss(out, sup, ctx, [0], 512, 0.05, 0.5, 0.1, 50.0)
    assert value.item() == pytest.approx(1 / 5 - _thr_inv(10.0), rel=1e-3)  # opacity weights cancel (uniform)
    assert fractions["front"] > 0.9 and sum(fractions.values()) == pytest.approx(1.0)
    value.backward()
    assert int((out.distance.grad != 0).sum()) == 512 and (out.distance.grad <= 0).all()  # farther
    assert int((out.opacity.grad != 0).sum()) == 512 and (out.opacity.grad >= 0).all()  # or fainter

    # dataset-INVALID pixels (ego, box-masked movers) and low-opacity pixels are never sampled
    sup.data.camera.labels.flags[...] = int(RayFlags.INVALID)
    assert outside_reprojection_loss(out, sup, ctx, [0], 512, 0.05, 0.5, 0.1, 50.0) == (None, {})
    out, sup, ctx = _render_inputs(expected_m=5.0, opacity=0.05, label_m=10.0)
    assert outside_reprojection_loss(out, sup, ctx, [0], 512, 0.05, 0.5, 0.1, 50.0, min_opacity=0.1) == (None, {})


def test_outside_reprojection_samples_small_floaters_but_not_blended_silhouettes() -> None:
    out, sup, ctx = _render_inputs(expected_m=5.0, opacity=0.9, label_m=10.0)
    with torch.no_grad():
        out.opacity.zero_()
        out.distance.zero_()
        out.opacity[0, 100, 100] = 0.3  # 1 px floater at 10 m over empty pixels
        out.distance[0, 100, 100] = 0.3 * 5.0
    value, fractions = outside_reprojection_loss(out, sup, ctx, [0], 512, 0.05, 0.5, 0.1, 50.0)
    assert value is not None and fractions["front"] == 1.0
    # a silhouette: opaque 8 m | blended 14 m | 20 m columns, all in front of a 30 m label
    out, sup, ctx = _render_inputs(expected_m=8.0, opacity=1.0, label_m=30.0)
    with torch.no_grad():
        out.distance[..., 150:151, :] = 14.0
        out.distance[..., 151:, :] = 20.0
    value, _ = outside_reprojection_loss(out, sup, ctx, [0], 10**6, 0.05, 0.5, 0.1, 50.0)
    value.backward()
    sampled_columns = (out.distance.grad[0, ..., 0] != 0).any(dim=0).nonzero()[:, 0].tolist()
    assert {149, 150, 151}.isdisjoint(sampled_columns)  # the columns touching the 8 -> 14 -> 20 m steps
    assert len(sampled_columns) == WH[0] - 3


def test_extra_values_are_weighted_into_the_total() -> None:
    losses = TrainingLosses(TrainingLossConfig(primitive_sky_cubemap=0, primitive_rgb=0, primitive_distance=0,
                                               primitive_distance_gradient=0, primitive_semantics=0,
                                               primitive_normal=0, primitive_velocity=0, outside_reprojection=0.1))
    pack = SimpleNamespace()
    losses._context_losses = lambda pack, context: ({}, [])
    result = losses.forward(pack, None, None, None, extra_values={"outside_reprojection": torch.tensor(2.0)})
    assert result.total_value.item() == pytest.approx(0.2)


def test_outside_reprojection_is_off_by_default() -> None:
    assert TrainingLossConfig().outside_reprojection == 0
    assert TrainingLossConfig.render_phase().outside_reprojection == 0
