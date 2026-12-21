"""nuScenes access shared by the G-05b scorers: scenes -> keyframe samples, LiDAR points in global / PLY world,
lidarseg ground truth in the 16 eval classes, camera frustum scope, class-list -> eval-class matrices.

Frames. The index world is the nuScenes global frame with each ego pose's z replaced by the pitch-integrated z
(``tools/index_export/pitch_z.py``; nuScenes' own ego z is 0 everywhere). ``load_nusc`` writes the same z into the
devkit's ego poses, so every pose read here matches the index (since 2026-12-05; the z = 0 run is in
``outputs/gfm_z0``). The PLY world is that frame minus ``world_origin`` (the translation of the index rig's first pose,
``merged.npz['world_origin']``), so ``x_ply = x_global - world_origin`` (``check_frames.py`` verifies both against
the devkit). Transforms follow the devkit: points in the LIDAR_TOP frame ->
ego pose at the LiDAR sample_data -> global. Quaternions in the nuScenes tables are wxyz.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from scipy.spatial.transform import Rotation


REPO = Path(__file__).resolve().parents[3]
NUSC_ROOT = Path("/home1/irteam/data/nuscenes")
NUSC_VERSION = "v1.0-trainval"
CLASS_DIR = REPO / "tools/gfm/classes"
CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
GT_IGNORE = 255
MAX_RANGE_M = 50.0


def load_nusc(root: Path = NUSC_ROOT, version: str = NUSC_VERSION):
    """The devkit, every scene's ego poses carrying the pitch-integrated z (as the index pickles do)."""
    from nuscenes.nuscenes import NuScenes

    from tools.index_export.pitch_z import patch_ego_poses

    nusc = NuScenes(version, str(root), verbose=False)
    patch_ego_poses(nusc)
    return nusc


def pose_matrix(record: dict) -> np.ndarray:
    """4 x 4 from a nuScenes ego_pose / calibrated_sensor record (rotation wxyz, translation xyz)."""
    w, x, y, z = record["rotation"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = record["translation"]
    return T


def class_matrix(map_yaml: Path, class_list_yaml: Path = CLASS_DIR / "class_list_v2.yaml") -> tuple[np.ndarray, list]:
    """(n_list, n_eval) 0/1 matrix M: ``p_eval = p_list @ M``. Classes mapped to ``ignore`` have a zero row, so
    their probability mass is dropped (a point or Gaussian with nothing left is unknown)."""
    names = [c["name"] for c in yaml.safe_load(class_list_yaml.read_text())["classes"]]
    spec = yaml.safe_load(map_yaml.read_text())
    eval_classes = list(spec["eval_classes"])
    M = np.zeros((len(names), len(eval_classes)), np.float32)
    for i, n in enumerate(names):
        tgt = spec["list_to_eval"][n]
        if tgt != "ignore":
            M[i, eval_classes.index(tgt)] = 1.0
    return M, eval_classes


def lidarseg_lut(nusc, map_yaml: Path = CLASS_DIR / "map_nuscenes_lidarseg.yaml") -> np.ndarray:
    """(256,) uint8: raw lidarseg index (0..31) -> eval class 0..15, ``GT_IGNORE`` for ignored / unmapped."""
    spec = yaml.safe_load(map_yaml.read_text())
    eval_classes = list(spec["eval_classes"])
    lut = np.full(256, GT_IGNORE, np.uint8)
    for idx, name in nusc.lidarseg_idx2name_mapping.items():
        tgt = spec["raw_to_eval"][name]
        if tgt != "ignore":
            lut[idx] = eval_classes.index(tgt)
    return lut


def scene_samples(nusc, scene_name: str) -> list[dict]:
    """The scene's keyframe samples in time order: sample token, LiDAR sample_data token, per-camera
    (sample_data token, timestamp us), and T_lidar_global (4 x 4) at the LiDAR sample_data."""
    scene = next(s for s in nusc.scene if s["name"] == scene_name)
    out, token = [], scene["first_sample_token"]
    while token:
        s = nusc.get("sample", token)
        lidar = nusc.get("sample_data", s["data"]["LIDAR_TOP"])
        calib = nusc.get("calibrated_sensor", lidar["calibrated_sensor_token"])
        ego = nusc.get("ego_pose", lidar["ego_pose_token"])
        cams = {}
        for c in CAMERAS:
            sd = nusc.get("sample_data", s["data"][c])
            cams[c] = (sd["token"], int(sd["timestamp"]))
        out.append({"sample_token": token, "lidar_token": lidar["token"], "lidar_path": lidar["filename"],
                    "lidar_t_us": int(lidar["timestamp"]), "cams": cams,
                    "T_lidar_global": pose_matrix(ego) @ pose_matrix(calib),
                    "T_ego_global": pose_matrix(ego), "T_lidar_ego": pose_matrix(calib)})
        token = s["next"]
    return out


def load_lidar(nusc, sample: dict, lut: np.ndarray | None = None) -> dict:
    """LIDAR_TOP of a sample: ``xyz`` (lidar frame, float64), ``xyz_global`` (float64), ``gt`` (uint8, eval class
    0..15 or ``GT_IGNORE``) if ``lut`` is given."""
    from nuscenes.utils.data_classes import LidarPointCloud

    xyz = LidarPointCloud.from_file(str(NUSC_ROOT / sample["lidar_path"])).points[:3].T.astype(np.float64)
    T = sample["T_lidar_global"]
    out = {"xyz": xyz, "xyz_global": xyz @ T[:3, :3].T + T[:3, 3]}
    if lut is not None:
        raw = np.fromfile(NUSC_ROOT / nusc.get("lidarseg", sample["lidar_token"])["filename"], dtype=np.uint8)
        if len(raw) != len(xyz):
            raise ValueError(f"{sample['sample_token']}: {len(raw)} lidarseg labels for {len(xyz)} points")
        out["gt"] = lut[raw]
    return out


def project(xyz_world: np.ndarray, c2w: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (n, 2) (pixel j's centre at x = j + 0.5) and camera z (n,) of world points."""
    p = (xyz_world - c2w[:3, 3]) @ c2w[:3, :3]  # = R^T (x - t)
    z = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([K[0, 0] * p[:, 0] / z + K[0, 2], K[1, 1] * p[:, 1] / z + K[1, 2]], -1)
    return uv, z


def frustum_scope(xyz_world: np.ndarray, ranges: np.ndarray, cams: list[dict], max_range: float = MAX_RANGE_M
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Scope of a LiDAR keyframe: points within ``max_range`` (3D, from the LiDAR) and inside >= 1 camera's image.
    ``cams``: dicts with ``c2w``, ``K``, ``wh``, ``t_us``. Returns ``scope_idx`` (ascending) and, per scoped point, the
    timestamp of the earliest-firing camera whose frustum contains it (the time at which dynamic Gaussians are
    placed for that point)."""
    t_best = np.full(len(xyz_world), np.iinfo(np.int64).max, np.int64)
    for cam in cams:
        uv, z = project(xyz_world, cam["c2w"], cam["K"])
        w, h = cam["wh"]
        inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        t_best[inside] = np.minimum(t_best[inside], cam["t_us"])
    keep = (ranges <= max_range) & (t_best < np.iinfo(np.int64).max)
    idx = np.nonzero(keep)[0]
    return idx, t_best[idx]


def arm_name(hist_file: str = "b3.npz", hist: str = "own", tau_w: float = 1.0) -> str:
    """Output name of a Gaussian arm; carries everything that changes its numbers (file, pass, tau_w) so ablation
    outputs never collide: ``b3-own-tau1``, ``b3-all-tau1``, ``a4-own-tau1``, ``b3-own-tau0.25``."""
    return f"{Path(hist_file).stem}-{hist}-tau{tau_w:g}"


def add_hist_args(ap) -> None:
    """The three options every scorer shares (US-013 ablations)."""
    ap.add_argument("--hist", choices=("own", "all"), default="own", help="which pass of the histogram file")
    ap.add_argument("--tau-w", type=float, default=1.0,
                    help="unknown = labelled weight < tau_w (native px); applied here, not the value baked in the file")
    ap.add_argument("--hist-file", "--b3-file", dest="hist_file", default="b3.npz",
                    help="file under outputs/gfm/b3/<scene>/ (b3.npz, a4.npz, ...)")
    ap.add_argument("--arm", default=None, help="override the derived arm name (e.g. b1)")
