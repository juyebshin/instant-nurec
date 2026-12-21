"""Check an ``index_to_ncore.py`` sequence against its index: NCore reader + camera model vs ``cv2.projectPoints``.

Runs in ``sjy-ncore``. For sampled frames of every camera it projects (a) the annotated box corners and (b) a random
subset of the instant-nurec PLY Gaussians two ways and reports the pixel difference:

* NCore: ``SequenceLoaderV4`` pose graph (camera -> world at the frame time, interpolated) and ``CameraModel`` (NCore
  world = UTM - world_origin; boxes read back from the cuboids component).
* Index: UTM points, the rig pose from the index at the frame time, ``cv2.projectPoints`` with the raw ``distortion``
  K / D. The rig pose is interpolated (slerp + lerp, like NCore) and, separately, the nearest index pose, which is
  what ``PMTIndexDataset._pose`` uses (the 10 Hz index has poses every ~10 ms).

It also compares the NCore camera -> world poses with the PLY export's ``cameras.npz`` ``c2w`` (the frame offset) and
writes overlay images.

    python tools/index_export/check_ncore.py --sequence-json <seq>/<seq>.json --index <10 Hz pkl> --ply <log>.ply \
        --cameras-npz <log>.cameras.npz --out-dir <dir>
"""
import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import SequenceComponentGroupsReader
from ncore.sensors import CameraModel
from scipy.spatial.transform import Rotation, Slerp


def read_ply_xyz(path: Path, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` random vertex positions of a binary little-endian PLY (all-float / uchar properties, packed)."""
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += f.readline()
    lines = header.decode().splitlines()
    count = int(next(ln for ln in lines if ln.startswith("element vertex")).split()[-1])
    kinds = {"float": "<f4", "uchar": "u1", "double": "<f8", "int": "<i4"}
    dtype = np.dtype([(ln.split()[2], kinds[ln.split()[1]]) for ln in lines if ln.startswith("property")])
    mm = np.memmap(path, dtype=dtype, mode="r", offset=len(header), shape=(count,))
    idx = np.sort(rng.choice(count, n, replace=False))
    return np.stack([mm["x"][idx], mm["y"][idx], mm["z"][idx]], 1).astype(np.float64)


def interp_pose(ts: np.ndarray, T: np.ndarray, t: int) -> np.ndarray:
    """slerp + lerp of the 4x4 ``T`` (N, 4, 4) at ``t``."""
    k = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1))
    a = (t - ts[k - 1]) / float(ts[k] - ts[k - 1])
    out = np.eye(4)
    out[:3, :3] = Slerp([0, 1], Rotation.from_matrix(T[[k - 1, k], :3, :3]))(a).as_matrix()
    out[:3, 3] = (1 - a) * T[k - 1, :3, 3] + a * T[k, :3, 3]
    return out


def project_ncore(model: CameraModel, T_cam_world: np.ndarray, pts_world: np.ndarray):
    """-> (uv (N, 2) NCore image points, valid (N,), z (N,)) of world points."""
    p = (pts_world - T_cam_world[:3, 3]) @ T_cam_world[:3, :3]  # R^T (p - t)
    z = p[:, 2]
    res = model.camera_rays_to_image_points((p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-9))
                                            .astype(np.float32))
    return res.image_points.numpy().astype(np.float64), res.valid_flag.numpy().astype(bool), z


def project_index(distortion: dict, T_cam_world: np.ndarray, pts_world: np.ndarray) -> np.ndarray:
    p = (pts_world - T_cam_world[:3, 3]) @ T_cam_world[:3, :3]
    uv, _ = cv2.projectPoints(p.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), np.asarray(distortion["K"], np.float64),
                              np.asarray(distortion["D"], np.float64))
    return uv.reshape(-1, 2)


def box_corners(centre, dim, R) -> np.ndarray:
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], np.float64)
    return (signs * np.asarray(dim, np.float64) / 2) @ np.asarray(R).T + np.asarray(centre)


def stats(name: str, d: np.ndarray) -> str:
    return (f"{name}: n={len(d):6d} max={d.max():.3f} p99={np.percentile(d, 99):.3f} median={np.median(d):.3f} px"
            if len(d) else f"{name}: n=0")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sequence-json", type=Path, required=True)
    ap.add_argument("--index", type=Path, required=True, help="the 10 Hz index pickle the sequence was made from")
    ap.add_argument("--ply", type=Path, required=True)
    ap.add_argument("--cameras-npz", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-frames", type=int, default=10, help="frames per camera, for boxes and for the PLY points")
    ap.add_argument("--n-points", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    with open(args.index, "rb") as f:
        index = pickle.load(f)
    loader = SequenceLoaderV4(SequenceComponentGroupsReader([args.sequence_json]))
    graph = loader.pose_graph
    origin = np.asarray(loader._poses_reader.get_static_pose("world", "world_global"), np.float64)[:3, 3]
    rig_t = np.asarray(index["rig"]["timestamps_us"], np.int64)
    rig_T = np.asarray(index["rig"]["T_ego_world"], np.float64)

    # 1. frame offset vs the PLY export's cameras.npz
    npz = np.load(args.cameras_npz)
    n_t, n_r = [], []
    for cam in loader.camera_ids:
        sel = np.flatnonzero(npz["camera"] == cam)
        for i in sel[:: max(1, len(sel) // 20)]:
            T = graph.evaluate_poses(cam, "world", np.array([int(npz["timestamps_us"][i])], dtype=np.int64))[0]
            n_t.append(np.linalg.norm(T[:3, 3].astype(np.float64) - npz["c2w"][i][:3, 3]))
            n_r.append(np.degrees(Rotation.from_matrix(T[:3, :3].T.astype(np.float64) @ npz["c2w"][i][:3, :3])
                                  .magnitude()))  # the float32 R is not exactly orthonormal; from_matrix projects
    print(f"world_origin (NCore world -> UTM): {origin}")
    print(f"NCore camera->world vs cameras.npz c2w over {len(n_t)} poses: translation max {max(n_t):.2e} m, "
          f"rotation max {max(n_r):.2e} deg")

    # 2. projections
    gauss = read_ply_xyz(args.ply, args.n_points, rng)  # in the NCore world frame
    obs_by_t: dict[int, list] = {}
    for o in loader.get_cuboid_track_observations():
        obs_by_t.setdefault(o.timestamp_us, []).append(o)
    tracks = index["tracks"]
    all_d = {"box": {"interp": [], "nearest": []}, "ply": {"interp": [], "nearest": []}}
    per_cam = {}
    overlay_done = set()
    for cam in loader.camera_ids:
        sensor = loader.get_camera_sensor(cam)
        model = CameraModel.from_parameters(sensor.model_parameters, device="cpu")
        dist = index["cameras"][cam]["distortion"]
        T_cam_ego = np.asarray(index["cameras"][cam]["T_cam_ego"], np.float64)
        ts = sensor.frames_timestamps_us[:, 1].astype(np.int64)
        assert (ts == np.array([f["t_us"] for f in index["frames"][cam]])).all()
        key_ids = [i for i, t in enumerate(ts) if t in obs_by_t]
        frame_sets = {"box": [key_ids[j] for j in np.linspace(0, len(key_ids) - 1, args.n_frames).round().astype(int)],
                      "ply": list(np.linspace(0, len(ts) - 1, args.n_frames).round().astype(int))}
        per_cam[cam] = {"box": {"interp": [], "nearest": []}, "ply": {"interp": [], "nearest": []}}
        for kind, frames in frame_sets.items():
            for i in frames:
                t = int(ts[i])
                T_cw_nc = graph.evaluate_poses(cam, "world", np.array([t], dtype=np.int64))[0].astype(np.float64)
                if kind == "box":
                    pts_nc, pts_idx = [], []
                    for o in obs_by_t[t]:
                        b = o.bbox3
                        pts_nc.append(box_corners(b.centroid, b.dim, Rotation.from_euler("xyz", b.rot).as_matrix()))
                        tr = tracks[o.track_id]
                        T_box = tr["T_box_world"][list(tr["timestamps_us"]).index(t)]
                        pts_idx.append(box_corners(T_box[:3, 3], tr["dims"], T_box[:3, :3]))
                    pts_nc, pts_idx = np.concatenate(pts_nc), np.concatenate(pts_idx)  # NCore world / UTM
                else:
                    pts_nc, pts_idx = gauss, gauss + origin
                uv, valid, z = project_ncore(model, T_cw_nc, pts_nc)
                keep = valid & (z > 1.0) & (z < 80.0) & (uv[:, 0] > 0) & (uv[:, 0] < dist["wh"][0]) \
                    & (uv[:, 1] > 0) & (uv[:, 1] < dist["wh"][1])
                if not keep.any():
                    continue
                T_ci = {"interp": interp_pose(rig_t, rig_T, t) @ T_cam_ego,
                        "nearest": rig_T[int(np.abs(rig_t - t).argmin())] @ T_cam_ego}
                for mode, T_cw_idx in T_ci.items():
                    uv_idx = project_index(dist, T_cw_idx, pts_idx)
                    d = np.linalg.norm(uv_idx[keep] - uv[keep], axis=1)
                    per_cam[cam][kind][mode].append(d)
                    all_d[kind][mode].append(d)
                    if mode == "interp" and kind == "box" and cam not in overlay_done and len(overlay_done) < 3 \
                            and keep.sum() >= 16:
                        jpeg = sensor.get_frame_handle(i).get_data().get_encoded_image_data()
                        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                        for j in range(0, len(uv), 8):  # 8 corners per box
                            if not keep[j:j + 8].all():
                                continue
                            c = uv[j:j + 8].round().astype(int)
                            edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5),
                                     (2, 6), (3, 7)]
                            for a, b2 in edges:
                                cv2.line(img, tuple(c[a]), tuple(c[b2]), (0, 255, 0), 2)  # NCore
                            for q in uv_idx[j:j + 8].round().astype(int):
                                cv2.circle(img, tuple(q), 5, (0, 0, 255), -1)  # index (cv2.projectPoints)
                        cv2.putText(img, f"{cam} t={t} green: NCore box edges, red: index corners", (20, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                        cv2.imwrite(str(args.out_dir / f"overlay_{cam}_{t}.jpg"), img)
                        overlay_done.add(cam)
    for cam, r in per_cam.items():
        for kind in ("box", "ply"):
            for mode in ("interp", "nearest"):
                d = np.concatenate(r[kind][mode]) if r[kind][mode] else np.zeros(0)
                print(f"{cam} {kind:3s} index pose {mode:7s} " + stats("diff", d))
    for kind in ("box", "ply"):
        for mode in ("interp", "nearest"):
            d = np.concatenate(all_d[kind][mode])
            print(f"ALL  {kind:3s} index pose {mode:7s} " + stats("diff", d))


if __name__ == "__main__":
    main()
