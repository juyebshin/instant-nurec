"""predict/dynamic_accumulate.py on a synthetic object: a box that drives and turns, whose front half is seen in the
first frames and its back half in the last ones. Accumulated, every frame must hold both halves where the object is."""

import math

import numpy as np
import torch

from instant_nurec.datasets.tracks import CuboidTracks, CuboidTracksDataPack
from instant_nurec.predict.dynamic_accumulate import accumulate_dynamic_layer, merge_cuboid_tracks
from instant_nurec.primitives.kelvin_primitive import KelvinDynamicLayer
from instant_nurec.utils.geometry import tquat_to_se3_matrix
from instant_nurec.utils.types import TrackFlags


T0 = 1_000_000
FRAMES = T0 + np.arange(9, dtype=np.int64) * 500_000  # 0 .. 4 s, 0.5 s apart
SPEED, YAW_RATE = 5.0, 0.2  # m/s along x, rad/s about z


def pose(t_us: np.ndarray) -> np.ndarray:
    """Box -> world (n, 4, 4) at t_us: centre (10 + 5 t, 2, 0), yaw 0.2 t."""
    t = (np.asarray(t_us) - T0) * 1e-6
    out = np.tile(np.eye(4), (len(t), 1, 1))
    c, s = np.cos(YAW_RATE * t), np.sin(YAW_RATE * t)
    out[:, 0, 0], out[:, 0, 1], out[:, 1, 0], out[:, 1, 1] = c, -s, s, c
    out[:, :3, 3] = np.stack([10 + SPEED * t, np.full_like(t, 2.0), np.zeros_like(t)], 1)
    return out


def box_points() -> np.ndarray:
    """Points on a 4 x 1.8 x 1.4 m box surface grid (box frame)."""
    g = np.linspace(-0.5, 0.5, 9)
    pts = [np.stack(np.meshgrid(g * 4, g * 1.8, [h], indexing="ij"), -1).reshape(-1, 3) for h in (0.0, 1.4)]
    pts += [np.stack(np.meshgrid(g * 4, [w], g * 1.4 + 0.7, indexing="ij"), -1).reshape(-1, 3) for w in (-0.9, 0.9)]
    return np.concatenate(pts)


def observed_layer() -> tuple[KelvinDynamicLayer, np.ndarray]:
    """Front half (x > 0) seen in frames 0-3, back half in frames 5-8; keyframes at the neighbouring frames."""
    canonical = box_points()
    rows_p, rows_t = [], []
    for k, t in enumerate(FRAMES):
        if k == 4:
            continue
        part = canonical[canonical[:, 0] > 0] if k < 4 else canonical[canonical[:, 0] < 0]
        times = np.array([t - 500_000, t, t + 500_000])
        P = pose(times)
        rows_p.append(np.stack([part @ P[j, :3, :3].T + P[j, :3, 3] for j in range(3)], 1))
        rows_t.append(np.tile(times, (len(part), 1)))
    positions = torch.tensor(np.concatenate(rows_p), dtype=torch.float32)
    n = len(positions)
    layer = KelvinDynamicLayer(
        max_densities=torch.full((n, 1), 0.9),
        keyframe_positions=positions,
        keyframe_timestamps_us=torch.tensor(np.concatenate(rows_t), dtype=torch.int64),
        rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        scales=torch.full((n, 3), 0.05),
        rgb=torch.full((n, 3), 0.5),
    )
    return layer, canonical


def tracks(dynamic: bool = True) -> CuboidTracks:
    t = T0 + np.arange(-1, 42, dtype=np.int64) * 100_000  # 10 Hz boxes, one step beyond each end
    return CuboidTracks.Factory.from_numpy(
        ["car"], [pose(t).astype(np.float32)], [t], [TrackFlags.DYNAMIC if dynamic else TrackFlags.NONE],
        cuboids_dims=[np.array([4.0, 1.8, 1.4], np.float32)], device=torch.device("cpu"))


def copies_in_box_frame(out: KelvinDynamicLayer) -> dict[int, np.ndarray]:
    """Each frame's copy (middle keyframe at that frame), moved back into the box frame by the true pose."""
    result = {}
    for t in FRAMES:
        sel = out.keyframe_timestamps_us[:, 1] == int(t)
        P = np.linalg.inv(pose(np.array([t]))[0])
        x = out.keyframe_positions[sel, 1].numpy().astype(np.float64)
        result[int(t)] = x @ P[:3, :3].T + P[:3, 3]
    return result


def nearest_error(a: np.ndarray, b: np.ndarray) -> float:
    """Max over a of the distance to the nearest point of b."""
    return float(np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).min(1).max())


def test_tracks_every_frame_holds_both_halves():
    layer, canonical = observed_layer()
    out = accumulate_dynamic_layer(layer, tracks(), torch.tensor(FRAMES), "tracks", voxel_size_m=0.0,
                                   cuboids_dims_padding=torch.ones(3))
    copies = copies_in_box_frame(out)
    observed = canonical[np.abs(canonical[:, 0]) > 1e-6]
    for t, x in copies.items():
        assert len(x) == len(layer), t  # every observed Gaussian, in every frame
        assert x[:, 0].min() < -1.5 and x[:, 0].max() > 1.5, t  # front and back
        assert nearest_error(x, observed) < 1e-3 and nearest_error(observed, x) < 1e-3, t
    # keyframes: previous / next frame, at the box poses there
    first = out.keyframe_timestamps_us[:, 1] == int(FRAMES[0])
    assert torch.equal(out.keyframe_timestamps_us[first][0], torch.tensor(FRAMES[0] + np.array([-500_000, 0, 500_000])))


def test_tracks_parked_box_is_not_accumulated():
    layer, _ = observed_layer()
    out = accumulate_dynamic_layer(layer, tracks(dynamic=False), torch.tensor(FRAMES), "tracks", voxel_size_m=0.0,
                                   cuboids_dims_padding=torch.ones(3))
    assert torch.equal(out.keyframe_positions, layer.keyframe_positions)


def test_learned_motion_every_frame_holds_both_halves():
    layer, canonical = observed_layer()
    out = accumulate_dynamic_layer(layer, tracks(), torch.tensor(FRAMES), "learned", voxel_size_m=0.0,
                                   cuboids_dims_padding=torch.ones(3), up=torch.tensor([0.0, 0.0, 1.0]))
    copies = copies_in_box_frame(out)
    observed = canonical[np.abs(canonical[:, 0]) > 1e-6]
    # life: first to last source time (frames 0-8, frame 4 unobserved but inside)
    assert sorted(copies) == [int(t) for t in FRAMES]
    for t, x in copies.items():
        assert x[:, 0].min() < -1.5 and x[:, 0].max() > 1.5, t
        # integrated, not exact: within a few cm over 4 s of 5 m/s with a 0.8 rad turn
        assert nearest_error(x, observed) < 0.05, (t, nearest_error(x, observed))


def test_voxel_merge_reduces_each_copy():
    layer, _ = observed_layer()
    out = accumulate_dynamic_layer(layer, tracks(), torch.tensor(FRAMES), "tracks", voxel_size_m=0.6,
                                   cuboids_dims_padding=torch.ones(3))
    per_frame = len(out) // len(FRAMES)
    assert len(out) == per_frame * len(FRAMES) and per_frame < len(layer)


def test_merge_cuboid_tracks_joins_chunks_without_their_extrapolated_ends():
    def window(lo: int, hi: int, shift: np.ndarray) -> CuboidTracksDataPack:
        t = T0 + np.arange(lo, hi, dtype=np.int64) * 100_000
        P = pose(t)
        P = np.concatenate([P[:1] @ np.linalg.inv(P[1:2]) @ P[:1], P, P[-1:] @ np.linalg.inv(P[-2:-1]) @ P[-1:]])
        t = np.concatenate([[t[0] - 100_000], t, [t[-1] + 100_000]])
        P = np.linalg.inv(shift) @ P  # the chunk's own frame
        tr = CuboidTracks.Factory.from_numpy(["car"], [P.astype(np.float32)], [t], [TrackFlags.DYNAMIC],
                                             cuboids_dims=[np.array([4.0, 1.8, 1.4], np.float32)],
                                             device=torch.device("cpu"))
        return CuboidTracksDataPack(tracks_data=tr.tracks_data, cuboidtracks_data=tr.cuboidtracks_data)

    shift = np.eye(4)
    shift[:3, 3] = [3.0, -1.0, 0.5]
    shift[:2, :2] = [[math.cos(0.3), -math.sin(0.3)], [math.sin(0.3), math.cos(0.3)]]
    merged = merge_cuboid_tracks([window(0, 20, np.eye(4)), window(15, 41, shift)],
                                 [torch.eye(4), torch.tensor(shift)], torch.device("cpu"))
    t = merged.tracks_timestamps_us.numpy()
    assert np.array_equal(t, T0 + np.arange(-1, 42) * 100_000)  # 0..40 real, one extrapolated step each side
    real = slice(1, -1)
    P = tquat_to_se3_matrix(merged.tracks_poses.data, unbatch=False).numpy()
    assert np.abs(P[real] - pose(t[real])).max() < 1e-4
