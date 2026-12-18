# SPDX-License-Identifier: Apache-2.0
"""Cross-window supervision (PMTIndexDatasetConfig.outside_supervision): frame sampling, box masks, observed space."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from instant_nurec.config_schema.dataset import OutsideSupervisionConfig
from instant_nurec.datasets.pmt_index import PMTIndexDataset, box_mask, interpolate_box, pinhole_parameters
from instant_nurec.training.cross_window import observed_space_mask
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
