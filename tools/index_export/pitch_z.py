"""Pitch-integrated ego z for nuScenes, whose ego poses all have z = 0.

nuScenes stores ``ego_pose.translation[2] = 0`` for every record but keeps the real attitude (pitch std ~1.25 deg),
so the elevation profile is recovered by advancing along the body-forward axis:

    dz_t = ds_t * (R_t e_x)_z = ds_t * R_t[2, 0],     ds_t = planar step between consecutive LIDAR_TOP poses

integrated over the scene's 20 Hz LIDAR_TOP chain from z = 0 at its first frame, then interpolated in time onto every
sample_data ego pose of the scene (LiDAR, cameras, radars; keyframes and sweeps), so all sensors stay consistent.
Only within-scene heights are recovered; the per-scene constant is unknown and set to 0. This is PseudoMapTrainer's
``RoGS/preprocess/process_nusc.py::compute_pitch_z``, which writes ``data/nuScenes_road_gt_pitchz/ego_z.json``;
``R[2, 0]`` is read off the matrix, not from pyquaternion's ``yaw_pitch_roll`` (wrong sign on q_z q_x when roll != 0).

Checked on the G-05b dev + eval-10 scenes (2026-12-05): equal to PMT's table at every LIDAR_TOP keyframe; LiDAR road
heights of different keyframes over the same 1 m cell spread 0.06-0.19 m instead of 0.6-2.0 m on the six scenes
that climb 1.8-11.8 m.
"""

from __future__ import annotations

import numpy as np

from pyquaternion import Quaternion


def scene_pitch_z(nusc, scene_name: str) -> tuple[np.ndarray, np.ndarray]:
    """(times in s, z in m) on the scene's LIDAR_TOP chain, z = 0 at the first frame."""
    scene = next(s for s in nusc.scene if s["name"] == scene_name)
    sd = nusc.get("sample_data", nusc.get("sample", scene["first_sample_token"])["data"]["LIDAR_TOP"])
    times, zs, prev_xy, acc = [], [], None, 0.0
    while True:
        ep = nusc.get("ego_pose", sd["ego_pose_token"])
        xy = np.asarray(ep["translation"][:2], np.float64)
        if prev_xy is not None:
            acc += float(np.linalg.norm(xy - prev_xy)) * Quaternion(ep["rotation"]).rotation_matrix[2, 0]
        prev_xy = xy
        times.append(sd["timestamp"] / 1e6)
        zs.append(acc)
        if not sd["next"]:
            break
        sd = nusc.get("sample_data", sd["next"])
    return np.asarray(times), np.asarray(zs)


def patch_ego_poses(nusc, scene_names: list[str] | None = None) -> dict[str, float]:
    """Write the pitch-integrated z into the devkit's cached ego_pose records of every sample_data of each scene (all
    scenes if None), in place, so every later ``nusc.get('ego_pose', ...)`` returns it. Idempotent: z is computed
    from x, y and the rotation only. Returns {ego_pose_token: z}."""
    names = [s["name"] for s in nusc.scene] if scene_names is None else scene_names
    table = {}
    for name in names:
        times, zs = scene_pitch_z(nusc, name)
        scene = next(s for s in nusc.scene if s["name"] == name)
        first = nusc.get("sample", scene["first_sample_token"])
        for channel_sd in first["data"].values():
            sd = nusc.get("sample_data", channel_sd)
            while True:
                z = float(np.interp(sd["timestamp"] / 1e6, times, zs))
                nusc.get("ego_pose", sd["ego_pose_token"])["translation"][2] = z
                table[sd["ego_pose_token"]] = z
                if not sd["next"]:
                    break
                sd = nusc.get("sample_data", sd["next"])
    return table
