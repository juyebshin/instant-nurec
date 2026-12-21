"""Native lifting cameras and their checks (G-05b plan Step 2; run before Step 1b, which relies on the same rays).

A lifting camera is a context frame of the B0 export at the index's native resolution (nuScenes 1600 x 900):
c2w = T_ego_world(t) @ T_cam_ego - world_origin (PLY world), K and wh from the index, rays (j + 0.5 - cx) / fx.

``--check`` verifies, for every context frame of every exported window of each scene:
1. pose: our c2w equals the window's ``cameras.npz`` c2w within 1e-4 m and 1e-4 deg;
2. K: the native K through ``CameraSubsampler.apply_camera_parameters`` (the model's crop + resize) equals the
   ``cameras.npz`` K within 1e-3 px;
3. rays: our camera-frame rays on the context grid equal the dataset's rendering rays (instant_nurec's sensorlib
   inverse projection on ``_generate_all_pixel_image_points``) within 1e-5 rad, pinning the half-pixel convention.

    python tools/gfm/cameras.py --check --scenes scene-0002,scene-0315
"""

from __future__ import annotations

import argparse
import pickle
import sys

from pathlib import Path

import cv2
import numpy as np
import torch

from scipy.spatial.transform import Rotation, Slerp


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from instant_nurec.datasets.instantnurec_base import CameraSubsampler
from instant_nurec.datasets.pmt_index import pinhole_parameters
from tools.gfm.common import REPO, chunk_plys, index_path, read_scenes


CONTEXT_WH = (504, 280)  # pa-multiview
EGO = 1  # KelvinSemanticClass.EGO (OTHERS, EGO, SKY, ROAD, MOVABLE)


def load_index(scene: str) -> dict:
    with open(index_path(scene), "rb") as f:
        index = pickle.load(f)
    index["_world_origin"] = np.asarray(index["rig"]["T_ego_world"][0][:3, 3], np.float64).copy()
    return index


def ego_pose(index: dict, t_us: int) -> np.ndarray:
    """T_ego_world at ``t_us`` in the index world (lerp translation, slerp rotation, clamped at the ends)."""
    ts = np.asarray(index["rig"]["timestamps_us"], np.int64)
    T = np.asarray(index["rig"]["T_ego_world"], np.float64)
    j = int(np.clip(np.searchsorted(ts, t_us), 1, len(ts) - 1))
    a = float(np.clip((t_us - ts[j - 1]) / max(ts[j] - ts[j - 1], 1), 0.0, 1.0))
    out = np.eye(4)
    out[:3, :3] = Slerp([0.0, 1.0], Rotation.from_matrix(T[j - 1:j + 1, :3, :3]))(a).as_matrix()
    out[:3, 3] = (1 - a) * T[j - 1, :3, 3] + a * T[j, :3, 3]
    return out


def native_c2w(index: dict, cam: str, t_us: int) -> np.ndarray:
    """OpenCV camera-to-world in the PLY world (index world - world_origin)."""
    c2w = ego_pose(index, t_us) @ np.asarray(index["cameras"][cam]["T_cam_ego"], np.float64)
    c2w[:3, 3] -= index["_world_origin"]
    return c2w


def native_camera(index: dict, cam: str, t_us: int):
    from tools.gfm.lift import LiftCamera

    meta = index["cameras"][cam]
    return LiftCamera(c2w=native_c2w(index, cam, t_us), K=np.asarray(meta["K"], np.float64),
                      wh=tuple(int(v) for v in meta["wh"]), t_us=int(t_us), name=cam)


def context_K(index: dict, cam: str, wh: tuple[int, int] = CONTEXT_WH) -> np.ndarray:
    """The native K through the model's crop + resize (``CameraSubsampler.apply_camera_parameters``)."""
    meta = index["cameras"][cam]
    params = CameraSubsampler(frame_width=wh[0], frame_height=wh[1]).apply_camera_parameters(
        pinhole_parameters(np.asarray(meta["K"], np.float64), tuple(meta["wh"])))
    (fx, fy), (cx, cy) = params.focal_length, params.principal_point
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)


def native_ego_mask(index: dict, cam: str, remap: np.ndarray | None = None) -> np.ndarray:
    """``PMTIndexDataset._ego_mask``'s rule at native resolution: EGO in at least half of up to 8 keyframe masks."""
    lut = np.asarray(index["semantic_lut"]) if remap is None else remap[np.asarray(index["semantic_lut"])]
    frames = [f for f in index["frames"][cam] if f["seg"] is not None]
    frames = [frames[i] for i in np.unique(np.linspace(0, len(frames) - 1, min(8, len(frames))).astype(int))]
    w, h = (int(v) for v in index["cameras"][cam]["wh"])
    if "seg_grid" in index["cameras"][cam] or "distortion" in index["cameras"][cam]:
        raise NotImplementedError(f"{cam}: masks on another grid; nuScenes masks are on the native grid")
    votes = np.zeros((h, w), np.int32)
    for f in frames:
        votes += lut[cv2.imread(f["seg"], cv2.IMREAD_UNCHANGED)] == EGO
    return votes * 2 >= max(len(frames), 1) if frames else np.zeros((h, w), bool)


def _dataset_camera_rays(K: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    """Camera-frame unit rays (H, W, 3) on a pinhole grid as the dataset's rendering path generates them."""
    from instant_nurec.utils.batch import CameraModelConverter
    from instant_nurec.utils.sensors.ray_gen import (
        _generate_all_pixel_image_points,
        _opencv_pinhole_image_points_to_camera_rays,
    )
    from ncore.sensors import CameraModel

    model = CameraModel.from_parameters(pinhole_parameters(K, wh), device=torch.device("cpu"))
    sensorlib = CameraModelConverter.convert(model, device=torch.device("cpu"))
    pts = _generate_all_pixel_image_points(wh, torch.device("cpu"), torch.float32)
    rays = _opencv_pinhole_image_points_to_camera_rays(pts, sensorlib.projection)
    return rays.reshape(wh[1], wh[0], 3).double().numpy()


def _our_camera_rays(K: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    w, h = wh
    v, u = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def check_scene(scene: str, export_dir: Path) -> tuple[list[str], dict]:
    index = load_index(scene)
    errors, worst = [], {"pose_m": 0.0, "pose_deg": 0.0, "K_px": 0.0, "ray_rad": 0.0}
    ray_checked = set()
    n_frames = 0
    for ply in chunk_plys(export_dir, scene):
        cams = np.load(ply.with_suffix(".cameras.npz"))
        if not np.allclose(cams["world_origin"], index["_world_origin"], atol=1e-6):
            errors.append(f"{ply.name}: world_origin {cams['world_origin']} != index {index['_world_origin']}")
        for c2w_x, K_x, wh_x, cam, t in zip(cams["c2w"], cams["K"], cams["wh"], cams["camera"].astype(str),
                                           cams["timestamps_us"]):
            n_frames += 1
            c2w = native_c2w(index, cam, int(t))
            dt = float(np.linalg.norm(c2w[:3, 3] - c2w_x[:3, 3]))
            dr = float(np.degrees(Rotation.from_matrix(c2w[:3, :3].T @ c2w_x[:3, :3]).magnitude()))
            dk = float(np.abs(context_K(index, cam, tuple(int(v) for v in wh_x)) - K_x).max())
            worst = {**worst, "pose_m": max(worst["pose_m"], dt), "pose_deg": max(worst["pose_deg"], dr),
                     "K_px": max(worst["K_px"], dk)}
            if dt > 1e-4 or dr > 1e-4:
                errors.append(f"{ply.name} {cam} {t}: pose off by {dt:.2e} m / {dr:.2e} deg")
            if dk > 1e-3:
                errors.append(f"{ply.name} {cam}: context K off by {dk:.2e} px")
            if cam not in ray_checked:  # K is fixed per camera: one ray check per camera
                ray_checked.add(cam)
                wh = tuple(int(v) for v in wh_x)
                ours, theirs = _our_camera_rays(K_x, wh), _dataset_camera_rays(K_x, wh)
                # atan2(|a x b|, a . b): arccos of a float32 dot product near 1 has ~3e-4 rad of round-off
                ang = float(np.arctan2(np.linalg.norm(np.cross(ours, theirs), axis=-1), (ours * theirs).sum(-1)).max())
                worst["ray_rad"] = max(worst["ray_rad"], ang)
                if ang > 1e-5:
                    errors.append(f"{cam}: rays differ from the dataset's by up to {ang:.2e} rad")
    worst["n_frames"] = n_frames
    return errors, worst


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", required=True)
    parser.add_argument("--export-dir", type=Path, default=REPO / "outputs/gfm/b0_export")
    parser.add_argument("--check", action="store_true", required=True)
    args = parser.parse_args()
    failed = 0
    for scene in read_scenes(args.scenes):
        errors, worst = check_scene(scene, args.export_dir)
        failed += bool(errors)
        summary = ", ".join(f"{k} {v:.2e}" if isinstance(v, float) else f"{k} {v}" for k, v in worst.items())
        print(f"{'FAIL' if errors else 'PASS'} {scene}: worst {summary}" + "".join(f"\n  {e}" for e in errors[:20]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
