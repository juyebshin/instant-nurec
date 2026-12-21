"""Frame sanity before any mIoU (G-05b plan Step 6): the road Gaussians sit on the lidarseg road surface.

Per scene: B0's ROAD Gaussians (``static_semantic == 3`` of ``merged.npz``, independent of the lifted labels) within
0-10 m (horizontal distance to the ego at the nearest keyframe) are compared with the local ground: the median z of
lidarseg ``driveable_surface`` points (all keyframes of the scene, PLY world) within 0.2 m in xy, requiring
``--min-points`` of them. Signed height = Gaussian z - local ground z. PASS iff |median| <= 0.2 m (F0's nuScenes bias
there is +0.045 m). Also reports the 10-20 m band, the IQR and the counts.

    python tools/gfm/eval/frame_sanity.py --scenes tools/gfm/scenes/eval10.txt
"""

from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.gfm.common import REPO, read_scenes
from tools.gfm.eval import nusc_io as N


ROAD = 3  # KelvinSemanticClass.ROAD
TOL_M = 0.2
BANDS = ((0.0, 10.0), (10.0, 20.0))


def signed_heights(gauss_xyz: np.ndarray, ground_xyz: np.ndarray, radius: float = 0.2, min_points: int = 3
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Per Gaussian, z minus the median z of ``ground_xyz`` points within ``radius`` in xy; returns (heights, valid)
    (``valid`` False where fewer than ``min_points`` ground points are that close)."""
    tree = cKDTree(ground_xyz[:, :2])
    lists = tree.query_ball_point(gauss_xyz[:, :2], radius)
    h = np.full(len(gauss_xyz), np.nan)
    for i, nb in enumerate(lists):
        if len(nb) >= min_points:
            h[i] = gauss_xyz[i, 2] - np.median(ground_xyz[nb, 2])
    return h, ~np.isnan(h)


def check_scene(scene: str, nusc, merged_dir: Path, min_points: int = 3, max_gaussians: int = 200_000) -> dict:
    m = np.load(merged_dir / scene / "merged.npz")
    world_origin = np.asarray(m["world_origin"], np.float64)
    road = np.nonzero(m["static_semantic"] == ROAD)[0]
    pos = m["static_positions"][road].astype(np.float64)
    lut = N.lidarseg_lut(nusc)
    names = list(__import__("yaml").safe_load((N.CLASS_DIR / "map_nuscenes_lidarseg.yaml").read_text())["eval_classes"])
    cls = names.index("driveable_surface")
    ground, ego_xy = [], []
    for s in N.scene_samples(nusc, scene):
        lid = N.load_lidar(nusc, s, lut)
        ground.append((lid["xyz_global"] - world_origin)[lid["gt"] == cls])
        ego_xy.append(s["T_ego_global"][:2, 3] - world_origin[:2])
    ground = np.concatenate(ground)
    dist = cKDTree(np.array(ego_xy)).query(pos[:, :2])[0]
    out = {"scene": scene, "n_road_gaussians": len(road), "n_ground_points": len(ground), "bands": {}}
    for lo, hi in BANDS:
        sel = np.nonzero((dist >= lo) & (dist < hi))[0]
        n_sel = len(sel)
        if n_sel > max_gaussians:  # seeded subsample: the median needs no more
            sel = np.sort(np.random.default_rng(0).choice(sel, max_gaussians, replace=False))
        h, ok = signed_heights(pos[sel], ground, 0.2, min_points)
        h = h[ok]
        out["bands"][f"{lo:g}-{hi:g}"] = {
            "n_gaussians": int(n_sel), "n_evaluated": len(sel), "n_with_ground": int(ok.sum()),
            "median_m": float(np.median(h)) if len(h) else None,
            "q25_q75_m": [float(x) for x in np.quantile(h, [0.25, 0.75])] if len(h) else None}
    near = out["bands"]["0-10"]
    out["pass"] = bool(near["median_m"] is not None and abs(near["median_m"]) <= TOL_M)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--merged-dir", type=Path, default=REPO / "outputs/gfm/merged")
    ap.add_argument("--out-dir", type=Path, default=REPO / "outputs/gfm/eval/checks")
    ap.add_argument("--min-points", type=int, default=3)
    args = ap.parse_args()
    nusc = N.load_nusc()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for scene in read_scenes(args.scenes):
        r = check_scene(scene, nusc, args.merged_dir, args.min_points)
        failed += not r["pass"]
        (args.out_dir / f"frame_sanity_{scene}.json").write_text(json.dumps(r, indent=1))
        b = r["bands"]["0-10"]
        print(f"{'PASS' if r['pass'] else 'FAIL'} {scene}: 0-10 m median {b['median_m']} m over {b['n_with_ground']:,} of "
              f"{b['n_gaussians']:,} road Gaussians; 10-20 m median {r['bands']['10-20']['median_m']}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
