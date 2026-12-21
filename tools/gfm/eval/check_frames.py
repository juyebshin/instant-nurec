"""One-off frame checks for the G-05b scorers (plan Step 6). Writes ``outputs/gfm/eval/checks/frames_<scene>.json``.

1. Index world == nuScenes global: the index rig's ego pose (``cameras.ego_pose``) at each CAM_FRONT keyframe vs the
   devkit ego_pose of that sample_data; the index T_cam_ego vs the devkit calibrated_sensor; LiDAR -> camera through our
   native c2w: lidarseg driveable_surface points should land on road pixels of the index semantic masks, vehicle
   points on movable pixels, with a 1 m shifted camera as positive control.
2. Keyframe k <-> sample k: the index CAM_FRONT keyframes' t_us vs the devkit CAM_FRONT sample_data timestamps, and
   per camera the index keyframe nearest to each reference frame vs the sample's own camera sample_data (this is the
   frame the export takes), and ``merged.npz``'s read-out bookkeeping.
3. Occ3D grid: ego frame at the LiDAR keyframe, [-40, 40]^2 x [-1, 5.4], 0.4 m; the axis order / flips of
   ``labels.npz`` are read off LiDAR points (which of the 8 candidate layouts puts the most object points into
   occupied voxels) and the assumed one is asserted.

    python tools/gfm/eval/check_frames.py --scenes scene-0002,scene-0315
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys

from pathlib import Path

import cv2
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.gfm import cameras as C
from tools.gfm.common import REPO, read_scenes
from tools.gfm.eval import nusc_io as N


OCC_ROOT = Path("/home1/irteam/data/occ3d/gts")
OCC_RANGE = (-40.0, -40.0, -1.0, 40.0, 40.0, 5.4)
OCC_VOXEL = 0.4
OCC_FREE = 17
ROADLIKE = (3, 5, 6)  # ROAD, LANE, CROSSWALK in the 8-class index lut
MOVABLE = 4


def check_poses(index: dict, samples: list[dict], nusc) -> dict:
    dt, dr = [], []
    from scipy.spatial.transform import Rotation

    for s in samples:
        cam_token, t = s["cams"]["CAM_FRONT"]
        sd = nusc.get("sample_data", cam_token)
        ego = N.pose_matrix(nusc.get("ego_pose", sd["ego_pose_token"]))
        ours = C.ego_pose(index, t)
        dt.append(float(np.linalg.norm(ours[:3, 3] - ego[:3, 3])))
        dr.append(float(np.degrees(Rotation.from_matrix(ours[:3, :3].T @ ego[:3, :3]).magnitude())))
    dcal = 0.0
    for c in N.CAMERAS:
        sd = nusc.get("sample_data", samples[0]["cams"][c][0])
        cal = N.pose_matrix(nusc.get("calibrated_sensor", sd["calibrated_sensor_token"]))
        dcal = max(dcal, float(np.abs(cal - index["cameras"][c]["T_cam_ego"]).max()))
        Kn = np.array(nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])["camera_intrinsic"])
        dcal = max(dcal, float(np.abs(Kn - index["cameras"][c]["K"]).max()))
    return {"ego_pose_trans_m_max": max(dt), "ego_pose_rot_deg_max": max(dr), "calib_K_T_cam_ego_max_abs": dcal,
            "n_keyframes": len(samples)}


def check_lidar_on_image(index: dict, samples: list[dict], nusc, lut: np.ndarray, every: int = 4) -> dict:
    """Fraction of lidarseg driveable points on road-class pixels / vehicle points on movable pixels, real vs 1 m
    shifted camera (control)."""
    world_origin = index["_world_origin"]
    sem_lut = np.asarray(index["semantic_lut"])
    hits = {"real": [0, 0, 0, 0], "control": [0, 0, 0, 0]}  # road hit, road n, mov hit, mov n
    eval_names = list(__import__("yaml").safe_load((N.CLASS_DIR / "map_nuscenes_lidarseg.yaml").read_text())["eval_classes"])
    drive = eval_names.index("driveable_surface")
    veh = [eval_names.index(n) for n in ("bus", "car", "truck", "trailer", "construction_vehicle")]
    for s in samples[::every]:
        lid = N.load_lidar(nusc, s, lut)
        pts = lid["xyz_global"] - world_origin
        rng = np.linalg.norm(lid["xyz"], axis=1)
        for cam in N.CAMERAS:
            t = s["cams"][cam][1]
            frames = {f["t_us"]: f for f in index["frames"][cam]}
            f = frames.get(t)
            if f is None or f["seg"] is None:
                continue
            seg = sem_lut[cv2.imread(f["seg"], cv2.IMREAD_UNCHANGED)]
            meta = index["cameras"][cam]
            for tag, shift in (("real", 0.0), ("control", 1.0)):
                c2w = C.native_c2w(index, cam, t).copy()
                c2w[:3, 3] += c2w[:3, 0] * shift  # 1 m along the camera's x axis
                uv, z = N.project(pts, c2w, np.asarray(meta["K"]))
                w, h = meta["wh"]
                ok = (z > 1) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1) & (rng < 30)
                px = seg[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
                gt = lid["gt"][ok]
                road = gt == drive
                mov = np.isin(gt, veh)
                hits[tag][0] += int(np.isin(px[road], ROADLIKE).sum())
                hits[tag][1] += int(road.sum())
                hits[tag][2] += int((px[mov] == MOVABLE).sum())
                hits[tag][3] += int(mov.sum())
    return {tag: {"driveable_on_road_pixels": v[0] / max(v[1], 1), "n_driveable": v[1],
                  "vehicle_on_movable_pixels": v[2] / max(v[3], 1), "n_vehicle": v[3]} for tag, v in hits.items()}


def check_keyframes(index: dict, samples: list[dict], merged_path: Path | None) -> dict:
    from tools.gfm.blocks import keyframe_indices

    out = {"n_samples": len(samples)}
    ref = "CAM_FRONT"
    kf = keyframe_indices(index, ref)
    idx_t = [index["frames"][ref][i]["t_us"] for i in kf]
    sample_t = [s["cams"][ref][1] for s in samples]
    out["ref_keyframes_equal"] = idx_t == sample_t
    out["n_index_keyframes"] = len(idx_t)
    worst = 0
    ok = True
    for cam in N.CAMERAS:
        cand = keyframe_indices(index, cam)
        t = np.array([index["frames"][cam][i]["t_us"] for i in cand], np.int64)
        for rt, s in zip(idx_t, samples):
            picked = int(t[int(np.abs(t - rt).argmin())])
            ok &= picked == s["cams"][cam][1]
            worst = max(worst, abs(picked - s["cams"][cam][1]))
    out["nearest_keyframe_equals_sample_camera"] = bool(ok)
    out["nearest_keyframe_max_dt_us"] = int(worst)
    if merged_path is not None and merged_path.exists():
        m = np.load(merged_path)
        starts, readout, rw = m["windows_start"], m["readout"], m["readout_window"]
        good = True
        for k, wi in zip(readout, rw):
            cams, ts = m[f"w{wi}_camera"].astype(str), m[f"w{wi}_timestamps_us"]
            for cam in N.CAMERAS:
                good &= int(samples[int(k)]["cams"][cam][1]) in set(ts[cams == cam].tolist())
        out["merged_readout_frames_in_window"] = bool(good)
        out["merged_readout_is_arange"] = bool((readout == np.arange(len(readout))).all())
        out["windows_start"] = starts.tolist()
        out["world_origin_equals_index"] = bool(np.allclose(m["world_origin"], index["_world_origin"], atol=1e-6))
    return out


def occ_voxel_ids(pts_ego: np.ndarray, layout: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Voxel indices of ego-frame points under a candidate layout ``(swap_xy, flip_x, flip_y)``."""
    swap, fx, fy = layout
    x, y, z = pts_ego[:, 0], pts_ego[:, 1], pts_ego[:, 2]
    if swap:
        x, y = y, x
    n = round((OCC_RANGE[3] - OCC_RANGE[0]) / OCC_VOXEL)
    i = np.floor((x - OCC_RANGE[0]) / OCC_VOXEL).astype(int)
    j = np.floor((y - OCC_RANGE[1]) / OCC_VOXEL).astype(int)
    k = np.floor((z - OCC_RANGE[2]) / OCC_VOXEL).astype(int)
    if fx:
        i = n - 1 - i
    if fy:
        j = n - 1 - j
    ok = (i >= 0) & (i < n) & (j >= 0) & (j < n) & (k >= 0) & (k < 16)
    return np.stack([i, j, k], -1), ok


def check_occ_grid(samples: list[dict], nusc, lut: np.ndarray, every: int = 4) -> dict:
    score = {lay: [0, 0] for lay in itertools.product((False, True), repeat=3)}
    shape_ok = True
    for s in samples[::every]:
        p = OCC_ROOT / s["scene"] / s["sample_token"] / "labels.npz"
        if not p.exists():
            continue
        lab = np.load(p)
        shape_ok &= lab["semantics"].shape == (200, 200, 16) and lab["mask_camera"].shape == (200, 200, 16)
        occupied = lab["semantics"] != OCC_FREE
        lid = N.load_lidar(nusc, s, lut)
        ego = lid["xyz"] @ s["T_lidar_ego"][:3, :3].T + s["T_lidar_ego"][:3, 3]
        sel = lid["gt"] != N.GT_IGNORE  # labelled points with real structure; ground is occupied in Occ3D too
        for lay, tally in score.items():
            vox, ok = occ_voxel_ids(ego[sel], lay)
            ok_v = vox[ok]
            tally[0] += int(occupied[ok_v[:, 0], ok_v[:, 1], ok_v[:, 2]].sum())
            tally[1] += int(sel.sum())
    frac = {str(lay): v[0] / max(v[1], 1) for lay, v in score.items()}
    best = max(score, key=lambda k: score[k][0])
    return {"shape_200x200x16": bool(shape_ok), "points_in_occupied_voxel_by_layout(swap_xy,flip_x,flip_y)": frac,
            "best_layout": list(best), "assumed_layout_is_best": best == (False, False, False),
            "range": list(OCC_RANGE), "voxel_m": OCC_VOXEL}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--merged-dir", type=Path, default=REPO / "outputs/gfm/merged")
    ap.add_argument("--out-dir", type=Path, default=REPO / "outputs/gfm/eval/checks")
    args = ap.parse_args()
    nusc = N.load_nusc()
    lut = N.lidarseg_lut(nusc)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for scene in read_scenes(args.scenes):
        index = C.load_index(scene)
        samples = N.scene_samples(nusc, scene)
        for s in samples:
            s["scene"] = scene
        res = {"scene": scene, "poses": check_poses(index, samples, nusc),
               "keyframes": check_keyframes(index, samples, args.merged_dir / scene / "merged.npz"),
               "lidar_on_image": check_lidar_on_image(index, samples, nusc, lut),
               "occ3d": check_occ_grid(samples, nusc, lut)}
        (args.out_dir / f"frames_{scene}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
