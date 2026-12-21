"""Per-instance accumulation of the merged dynamic layer (``PrimitiveMergeConfig.accumulate_dynamic``).

Each dynamic Gaussian is seen at one source time (its middle keyframe). Rendered at time t, the plain dynamic layer
therefore shows an object only through the Gaussians of the frames next to t. Accumulation instead gathers, for each
box instance, the Gaussians of every frame it was seen in, and puts all of them into each frame:

1. Association: every dynamic Gaussian goes to the box that contains it at its source time (both passes of
   ``associate_points_with_cuboid_tracks``, as ``KelvinInferenceModel._compute_motion`` and ``tools/track_edit.py``
   do). Unassociated Gaussians stay in the layer unchanged.
2. Instance trajectory T(t), mapping the instance frame to the merged world:
   - ``motion_source="tracks"``: the box pose (the instance frame is the box frame);
   - ``motion_source="learned"``: a rigid motion integrated from the Gaussians' own learned motion (their previous /
     next keyframes). Per source time, the instance's Gaussians (those moving with the median) give one velocity
     sample: their mean's displacement (translation) and a 2D Kabsch turn about the rig's up axis (yaw); T(t) chains
     these samples from the first source time (the instance frame is the world at that time). The boxes only decide which Gaussians form the instance;
     their poses are not used.
3. Every Gaussian goes to the instance frame, x_c = T(t_source)^-1 x, its rotation turned the same way; with a voxel
   size the instance's Gaussians are then KL-merged there (``KelvinStaticLayer.voxelize``).
4. For every frame time t_k of the reference camera within the instance's life (tracks: the box track's span;
   learned: from its first to its last source time), one copy of the instance's Gaussians is placed at T(t_k), with
   the layer's usual three keyframes (previous frame, t_k, next frame; held at the ends of the life), so the result is
   an ordinary dynamic layer with the usual edge falloff.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from instant_nurec.datasets.tracks import CuboidTracks, CuboidTracksDataPack
from instant_nurec.primitives.kelvin_primitive import KelvinDynamicLayer, KelvinStaticLayer
from instant_nurec.utils.geometry import quat_mult_xyzw, se3_matrix_inverse, so3_matrix_to_quat, tquat_to_se3_matrix
from instant_nurec.utils.misc import unpack_optional
from instant_nurec.utils.motion import associate_points_with_cuboid_tracks, cuboid_track_time_bounds_us
from instant_nurec.utils.types import TrackFlags


logger = logging.getLogger(__name__)

# Learned-motion velocity samples (step 2): inliers are the Gaussians whose displacement is within INLIER_M (m) of the
# median one; a yaw rate is fitted only from at least YAW_MIN_POINTS inliers spread at least YAW_MIN_SPREAD_M (m, RMS
# in the ground plane), and clamped to YAW_MAX_RATE (rad/s).
INLIER_M = 0.5
YAW_MIN_POINTS = 20
YAW_MIN_SPREAD_M = 0.3
YAW_MAX_RATE = 1.0


def merge_cuboid_tracks(
    packs: list[CuboidTracksDataPack], rig_transforms: list[torch.Tensor], device: torch.device
) -> CuboidTracks | None:
    """The chunks' cuboid tracks as one track set in the merged (first chunk's) frame.

    Each chunk holds its tracks around its own span, in its own frame, with a one-step extrapolated pose at each end
    (``PMTIndexDataset._track_window`` / ``NCoreInstantNuRecDataset._compute_cuboid_tracks``). Per track id, the real
    poses of all chunks are moved into the merged frame (``rig_transforms[b]``: chunk b -> merged) and joined by
    timestamp, then one extrapolated pose is added again at each end. A track is DYNAMIC if it is in any chunk.
    None when no track has two real poses."""
    poses: dict[str, dict[int, np.ndarray]] = {}
    dims: dict[str, np.ndarray] = {}
    flags: dict[str, int] = {}
    for pack, transform in zip(packs, rig_transforms):
        tracks = CuboidTracks.Factory.from_pack(pack)
        if tracks.n_tracks == 0:
            continue
        matrices = tquat_to_se3_matrix(tracks.tracks_poses.data.detach().cpu().double(), unbatch=False).numpy()
        stamps = tracks.tracks_timestamps_us.cpu().numpy()
        packinfo = tracks.tracks_packinfo.cpu().numpy()
        T = transform.detach().cpu().double().numpy()
        for k, track_id in enumerate(tracks.tracks_id):
            start, n = (int(v) for v in packinfo[k])
            track = poses.setdefault(track_id, {})
            for i in range(start + 1, start + n - 1):  # the window's real boxes, not its extrapolated ends
                track.setdefault(int(stamps[i]), T @ matrices[i])
            dims[track_id] = tracks.cuboids_dims[k].cpu().numpy()
            flags[track_id] = flags.get(track_id, 0) | int(tracks.tracks_flags[k])
    ids, out_poses, out_stamps, out_flags, out_dims = [], [], [], [], []
    for track_id, track in poses.items():
        if len(track) < 2:
            continue
        t = np.array(sorted(track), np.int64)
        P = np.stack([track[int(s)] for s in t])
        pre, post = (P[0] @ np.linalg.inv(P[1])) @ P[0], (P[-1] @ np.linalg.inv(P[-2])) @ P[-1]
        ids.append(track_id)
        out_poses.append(np.concatenate([pre[None], P, post[None]]).astype(np.float32))
        out_stamps.append(np.concatenate([[t[0] - (t[1] - t[0])], t, [t[-1] + (t[-1] - t[-2])]]).astype(np.int64))
        out_flags.append(TrackFlags(flags[track_id]))
        out_dims.append(dims[track_id].astype(np.float32))
    if not ids:
        return None
    return CuboidTracks.Factory.from_numpy(ids, out_poses, out_stamps, out_flags, cuboids_dims=out_dims, device=device)


def _turn_quaternions(R: torch.Tensor, rotations_wxyz: torch.Tensor) -> torch.Tensor:
    """wxyz quaternions (n, 4) turned by rotation matrices (n, 3, 3) or (3, 3)."""
    q = so3_matrix_to_quat(R, unbatch=False).to(rotations_wxyz.dtype)
    q = q.expand(len(rotations_wxyz), 4) if len(q) == 1 else q
    return quat_mult_xyzw(q, rotations_wxyz[:, [1, 2, 3, 0]])[:, [3, 0, 1, 2]]


def _axis_rotation(axis: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotations (n, 3, 3) by ``angles`` (n,) rad about the unit ``axis`` (3,) (Rodrigues)."""
    K = torch.zeros(3, 3, dtype=axis.dtype, device=axis.device)
    K[0, 1], K[0, 2], K[1, 2] = -axis[2], axis[1], -axis[0]
    K = K - K.T
    s, c = torch.sin(angles)[:, None, None], torch.cos(angles)[:, None, None]
    return torch.eye(3, dtype=axis.dtype, device=axis.device) + s * K + (1 - c) * (K @ K)


class TrackTrajectory:
    """T(t) of one box track: its pose, held at the first / last pose outside the track (as the warp does)."""

    def __init__(self, tracks: CuboidTracks, track: int):
        self.tracks, self.track = tracks, track
        idx = torch.tensor([track], dtype=tracks.tracks_packinfo.dtype, device=tracks.device)
        bounds = cuboid_track_time_bounds_us(tracks, idx)[0]
        self.lo, self.hi = int(bounds[0]), int(bounds[1])

    def span_us(self) -> tuple[int, int]:
        return self.lo, self.hi

    def __call__(self, t_us: torch.Tensor) -> torch.Tensor:
        idx = torch.full_like(t_us, self.track, dtype=self.tracks.tracks_packinfo.dtype)
        pose = self.tracks.interpolate_tracks_poses(t_us.clamp(self.lo, self.hi), idx)
        return tquat_to_se3_matrix(pose.data.float(), unbatch=False)


class FlowTrajectory:
    """T(t) of one instance integrated from its Gaussians' learned motion (module docstring, step 2).

    ``keyframe_positions`` (n, 3, 3) and ``keyframe_timestamps_us`` (n, 3) are the instance's Gaussians'
    (previous, source, next) keyframes in the merged frame; ``up`` (3,) is the rig's up axis there."""

    def __init__(self, keyframe_positions: torch.Tensor, keyframe_timestamps_us: torch.Tensor, up: torch.Tensor):
        source = keyframe_timestamps_us[:, 1]
        self.times, group = torch.unique(source, sorted=True, return_inverse=True)
        self.up = torch.nn.functional.normalize(up.to(keyframe_positions), dim=0)
        pivots, velocities, rates = [], [], []
        for g in range(len(self.times)):
            sel = group == g
            p0, p1, p2 = (keyframe_positions[sel, k] for k in range(3))
            dt = (keyframe_timestamps_us[sel, 2] - keyframe_timestamps_us[sel, 0]).double().median().item() * 1e-6
            displacement = p2 - p0
            # inliers: near the median displacement (Gaussians that do not move with the instance are left out)
            inliers = torch.linalg.norm(displacement - displacement.median(dim=0).values, dim=-1) <= INLIER_M
            p0, p1, p2 = p0[inliers], p1[inliers], p2[inliers]
            # the inliers' mean moves rigidly with them: its displacement is the translation about that pivot
            pivots.append(p1.mean(dim=0))
            velocities.append((p2.mean(dim=0) - p0.mean(dim=0)) / max(dt, 1e-3))
            rates.append(self._yaw_rate(p0, p2, dt))
        self.pivots, self.velocities = torch.stack(pivots), torch.stack(velocities)
        self.rates = torch.stack(rates)
        # chain: T[j + 1] = step_j(s_{j+1} - s_j) T[j], T[0] = identity
        poses = [torch.eye(4, dtype=keyframe_positions.dtype, device=keyframe_positions.device)]
        for j in range(len(self.times) - 1):
            poses.append(self._step(j, (self.times[j + 1] - self.times[j]).double() * 1e-6)[0] @ poses[-1])
        self.poses = torch.stack(poses)

    def _yaw_rate(self, p0: torch.Tensor, p2: torch.Tensor, dt: float) -> torch.Tensor:
        """Turn rate (rad/s) about ``up`` from previous -> next positions; 0 when too few or too close together."""
        a = p0 - p0.mean(dim=0)
        b = p2 - p2.mean(dim=0)
        a, b = a - (a @ self.up)[:, None] * self.up, b - (b @ self.up)[:, None] * self.up  # onto the ground plane
        if len(a) < YAW_MIN_POINTS or a.square().sum(-1).mean().sqrt() < YAW_MIN_SPREAD_M or dt <= 0:
            return torch.zeros((), dtype=p0.dtype, device=p0.device)
        # 2D Kabsch about up: the angle maximising sum b . R(angle) a
        sin = (torch.linalg.cross(a, b) @ self.up).sum()
        cos = (a * b).sum()
        return (torch.atan2(sin, cos) / dt).clamp(-YAW_MAX_RATE, YAW_MAX_RATE)

    def _step(self, j: torch.Tensor | int, dt_s: torch.Tensor) -> torch.Tensor:
        """The motion over ``dt_s`` (n,) seconds from sample ``j`` (n,) on, at that sample's rates: a turn about the up
        axis through its pivot, plus the pivot's translation. (Each velocity holds for its own pivot only, so samples
        are not averaged.)"""
        j = torch.as_tensor(j, device=self.times.device).reshape(-1)
        dt_s = dt_s.reshape(-1).to(self.velocities.dtype)
        rate, velocity = self.rates[j], self.velocities[j]
        R = _axis_rotation(self.up, rate * dt_s)
        pivot = self.pivots[j]
        out = torch.eye(4, dtype=R.dtype, device=R.device).repeat(len(j), 1, 1)
        out[:, :3, :3] = R
        out[:, :3, 3] = pivot + velocity * dt_s[:, None] - (R @ pivot[:, :, None])[:, :, 0]
        return out

    def span_us(self) -> tuple[int, int]:
        return int(self.times[0]), int(self.times[-1])

    def __call__(self, t_us: torch.Tensor) -> torch.Tensor:
        """Poses (n, 4, 4) at ``t_us`` (n,); before the first / after the last sample, that sample's motion goes on
        (only the keyframes next to the first / last frame of the life reach there)."""
        j = (torch.searchsorted(self.times, t_us.contiguous(), right=True) - 1).clamp(0, len(self.times) - 1)
        return self._step(j, (t_us - self.times[j]).double() * 1e-6) @ self.poses[j]


def _transform(T: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Points x (n, 3) by transforms T (n, 4, 4) or (4, 4)."""
    return (x[..., None, :] @ T[..., :3, :3].transpose(-1, -2))[..., 0, :] + T[..., :3, 3]


def _neighbour_times(frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each frame's previous / next frame time; one gap beyond the first / last frame (0.5 s for a single frame)."""
    if len(frames) == 1:
        return frames - 500_000, frames + 500_000
    prev = torch.cat([frames[:1] - (frames[1] - frames[0]), frames[:-1]])
    nxt = torch.cat([frames[1:], frames[-1:] + (frames[-1] - frames[-2])])
    return prev, nxt


def accumulate_instance(
    layer: KelvinDynamicLayer,
    trajectory: TrackTrajectory | FlowTrajectory,
    frame_times_us: torch.Tensor,
    voxel_size_m: float,
) -> KelvinDynamicLayer:
    """One instance's dynamic Gaussians (``layer``) -> a copy of all of them at every frame time of its life.
    ``frame_times_us`` are sorted and unique."""
    source_t = layer.keyframe_timestamps_us[:, 1]
    T_source_inv = se3_matrix_inverse(trajectory(source_t), unbatch=False)
    canonical = KelvinStaticLayer(
        positions=_transform(T_source_inv, layer.keyframe_positions[:, 1]),
        rotations=_turn_quaternions(T_source_inv[:, :3, :3], layer.rotations),
        scales=layer.scales,
        densities=layer.max_densities,
        rgb=layer.rgb,
    )
    if voxel_size_m > 0:
        canonical = canonical.voxelize(voxel_size_m)
    lo, hi = trajectory.span_us()
    frames = frame_times_us[(frame_times_us >= lo) & (frame_times_us <= hi)]
    if len(frames) == 0:  # a life between two frames: the frame nearest to it
        frames = frame_times_us[(frame_times_us - (lo + hi) // 2).abs().argmin()].reshape(1)
    prev, nxt = _neighbour_times(frame_times_us)
    k = torch.searchsorted(frame_times_us, frames)
    times = torch.stack([prev[k], frames, nxt[k]], dim=1)  # (K, 3)
    poses = trajectory(times.reshape(-1)).reshape(len(frames), 3, 4, 4)
    n, K = len(canonical), len(frames)
    positions = torch.einsum("kjab,nb->knja", poses[..., :3, :3], canonical.positions) + poses[:, None, :, :3, 3]
    rotations = torch.cat([_turn_quaternions(poses[i, 1, :3, :3], canonical.rotations) for i in range(K)])
    return KelvinDynamicLayer(
        max_densities=canonical.densities.repeat(K, 1),
        keyframe_positions=positions.reshape(K * n, 3, 3),
        keyframe_timestamps_us=times[:, None].expand(K, n, 3).reshape(K * n, 3).contiguous(),
        rotations=rotations,
        scales=canonical.scales.repeat(K, 1),
        rgb=canonical.rgb.repeat(K, 1),
        falloff=layer.falloff,
    )


@torch.autocast(device_type="cuda", enabled=False)
def accumulate_dynamic_layer(
    layer: KelvinDynamicLayer,
    tracks: CuboidTracks,
    frame_times_us: torch.Tensor,
    motion_source: str,
    voxel_size_m: float,
    cuboids_dims_padding: torch.Tensor | None,
    up: torch.Tensor | None = None,
) -> KelvinDynamicLayer:
    """The merged dynamic layer with every box instance's Gaussians accumulated into every frame of its life
    (module docstring). ``tracks`` and ``layer`` share the merged frame; ``frame_times_us`` are the reference camera's
    frame times; ``up`` (the rig's up axis in that frame) is needed for ``motion_source="learned"``."""
    if len(layer) == 0 or tracks.n_tracks == 0:
        return layer
    device = layer.device()
    tracks = tracks.to_device(device)
    frame_times_us = torch.unique(frame_times_us.to(device), sorted=True)
    tracks_idx = associate_points_with_cuboid_tracks(
        points=layer.keyframe_positions[:, 1].float(),
        points_timestamps_us=layer.keyframe_timestamps_us[:, 1:2],
        points_dynamic_mask=torch.ones(len(layer), 1, dtype=torch.bool, device=device),
        cuboid_tracks=tracks,
        cuboids_dims_padding=cuboids_dims_padding.to(device) if cuboids_dims_padding is not None else None,
    ).squeeze(-1).long()
    if motion_source == "tracks":  # the layer holds the Gaussians of DYNAMIC tracks; parked boxes are static
        dynamic = (tracks.tracks_flags.to(device) & TrackFlags.DYNAMIC) != 0
        tracks_idx[(tracks_idx >= 0) & ~dynamic[tracks_idx.clamp_min(0)]] = -1
    elif up is None:
        raise ValueError("learned-motion accumulation needs the rig's up axis")
    layers = [layer.mask(tracks_idx < 0)]
    for track in torch.unique(tracks_idx[tracks_idx >= 0]).tolist():
        instance = layer.mask(tracks_idx == track)
        trajectory = (
            TrackTrajectory(tracks, track) if motion_source == "tracks"
            else FlowTrajectory(instance.keyframe_positions, instance.keyframe_timestamps_us,
                                unpack_optional(up).to(device=device, dtype=torch.float32))
        )
        accumulated = accumulate_instance(instance, trajectory, frame_times_us, voxel_size_m)
        logger.debug("Track %s: %d dynamic Gaussians -> %d accumulated", tracks.tracks_id[track], len(instance),
                     len(accumulated))
        layers.append(accumulated)
    n_instances = len(layers) - 1
    out = KelvinDynamicLayer.concatenate(layers)
    logger.info("Dynamic accumulation (%s motion, voxel %.3g m): %d instances, %d -> %d dynamic Gaussians "
                "(%d unassociated kept as they were)", motion_source, voxel_size_m, n_instances, len(layer), len(out),
                len(layers[0]))
    return out
