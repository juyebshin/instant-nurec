"""E-occ (G-05b plan Step 6): Occ3D-nuScenes voxel occupancy and semantics from the Gaussians (or B1's labelled points).

Grid: ego frame at the LiDAR keyframe (ego pose of the LIDAR_TOP sample_data), x in [-40, 40], y in [-40, 40], z in
[-1, 5.4], 0.4 m voxels, ``labels.npz`` arrays indexed [ix, iy, iz] (200 x 200 x 16; asserted, layout verified by
``check_frames.py``). GT class 0..16 and 17 = free; ``mask_camera`` selects the evaluated voxels.

Voxeliser input is (centres, weights, probs, known). A voxel is occupied iff it holds >= 1 centre; its label is the
argmax of the summed ``weight * probs`` over known centres (UNKNOWN column 18 when no known mass is left), unoccupied
voxels are free (17).
- B3: static Gaussians with opacity > 0.5, weight = opacity, probs = the histogram's p mapped through
  ``map_occ3d.yaml`` (sky -> free; list classes mapped to ``others``; an ``ignore`` row would drop its mass). Dynamic
  Gaussians of the window that reads out the keyframe, placed at the timestamp of the earliest-firing keyframe camera
  whose frustum contains them at that time (outside every frustum they are dropped, as mask_camera excludes those
  voxels anyway). Unknown Gaussians are occupied but cast no vote.
- B1 (``--points-arm b1``): the per-point files' labelled in-scope points, weight 1, one-hot of ``pred + 1``.

Metrics on ``mask_camera`` voxels, pooled over samples: geometry IoU (occupied = class != 17) and semantic confusion
(18 GT x 19 predicted columns, column 18 = unknown, a miss); mIoU over the 17 object / surface classes present in GT
(``miou``), and including free (``miou_with_free``). Percentage points.

    python tools/gfm/eval/e_occ.py [--hist own|all] [--tau-w 1] [--hist-file b3.npz | --points-arm b1] --scenes tools/gfm/scenes/eval10.txt
"""

from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.gfm import cameras as C
from tools.gfm.common import REPO, read_scenes
from tools.gfm.eval import nusc_io as N
from tools.gfm.eval import points as P
from tools.gfm.eval import vote as V


OCC_ROOT = Path("/home1/irteam/data/occ3d/gts")
LO = np.array([-40.0, -40.0, -1.0])
VOXEL = 0.4
SHAPE = (200, 200, 16)
FREE = 17
N_GT = 18
UNKNOWN_COL = 18
N_COLS = 19


def voxelize(centres: np.ndarray, weights: np.ndarray, probs: np.ndarray, known: np.ndarray
             ) -> tuple[np.ndarray, np.ndarray]:
    """(label (200, 200, 16) int16 in 0..18, occupied (200, 200, 16) bool) from ego-frame centres."""
    ijk = np.floor((np.asarray(centres, np.float64) - LO) / VOXEL).astype(np.int64)
    ok = np.all((ijk >= 0) & (ijk < np.array(SHAPE)), axis=1)
    lin = np.ravel_multi_index(tuple(ijk[ok].T), SHAPE)
    uniq, inv = np.unique(lin, return_inverse=True)
    mass = np.zeros((len(uniq), N_GT))
    w = (np.asarray(weights, np.float64)[ok] * known[ok])[:, None] * probs[ok]
    for c in range(N_GT):
        mass[:, c] = np.bincount(inv, weights=w[:, c], minlength=len(uniq))
    label = np.full(int(np.prod(SHAPE)), FREE, np.int16)
    occupied = np.zeros(int(np.prod(SHAPE)), bool)
    occupied[uniq] = True
    label[uniq] = np.where(mass.sum(1) > 0, mass.argmax(1), UNKNOWN_COL)
    return label.reshape(SHAPE), occupied.reshape(SHAPE)


def score_voxels(label: np.ndarray, occupied: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """(confusion (18, 19), geometry counts) on the ``mask`` voxels of one sample."""
    m = mask.astype(bool)
    conf = np.bincount(gt[m].astype(np.int64) * N_COLS + label[m], minlength=N_GT * N_COLS).reshape(N_GT, N_COLS)
    g, p = gt[m] != FREE, occupied[m]
    return conf, {"tp": int((g & p).sum()), "fp": int((~g & p).sum()), "fn": int((g & ~p).sum())}


def miou(conf: np.ndarray, with_free: bool = False) -> float:
    conf = np.asarray(conf, np.float64)
    tp = np.diag(conf[:, :N_GT])
    row = conf.sum(1)
    fp = conf[:, :N_GT].sum(0) - tp
    n = N_GT if with_free else FREE
    present = row[:n] > 0
    iou = 100.0 * tp[:n] / np.where(present, row[:n] + fp[:n], 1.0)
    return float(iou[present].mean()) if present.any() else float("nan")


def summarize(conf: np.ndarray, geo: dict) -> dict:
    tp, fp, fn = geo["tp"], geo["fp"], geo["fn"]
    conf = np.asarray(conf)
    tpc = np.diag(conf[:, :N_GT]).astype(np.float64)
    row, fpc = conf.sum(1), conf[:, :N_GT].sum(0) - tpc
    per_class = [None if row[c] == 0 else float(100.0 * tpc[c] / (row[c] + fpc[c])) for c in range(N_GT)]
    return {"geometry_iou": float(100.0 * tp / max(tp + fp + fn, 1)), "miou": miou(conf), "miou_with_free": miou(conf, True),
            "per_class_iou": per_class, "geometry": geo}


def b3_voxel_inputs(k: int, sample: dict, index: dict, ctx: dict) -> tuple:
    """Centres in the ego frame, weights, probs, known for keyframe ``k`` (B3)."""
    wo, M, tau_w, n_classes = ctx["world_origin"], ctx["M"], ctx["tau_w"], ctx["n_classes"]
    T = sample["T_ego_global"]
    R, t = T[:3, :3], T[:3, 3] - wo  # ego pose in the PLY world
    to_ego = lambda x: (np.asarray(x, np.float64) - t) @ R
    # static: opacity > 0.5 Gaussians within the grid's bounding circle
    pos = ctx["static_pos"]
    near = np.nonzero(np.abs(pos[:, 0] - t[0]) < 60.0)[0]
    near = near[np.abs(pos[near, 1] - t[1]) < 60.0]
    parts = [(to_ego(pos[near]), ctx["static_opa"][near], *V.hist_to_eval(ctx["H_static"][ctx["static_rows"][near]],
                                                                         n_classes, M, tau_w))]
    layer, rows = ctx["layers"][int(ctx["readout_window"][k])]
    if layer is not None:
        claimed = np.zeros(len(rows), bool)
        for cam in sorted(P.sample_cameras(index, sample), key=lambda c: c["t_us"]):
            dpos, _, _, dopa = P.dynamic_at(layer, cam["t_us"])
            uv, z = N.project(dpos, cam["c2w"], cam["K"])
            w, h = cam["wh"]
            inside = ((z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h) & ~claimed
                      & (dopa > 0.5))
            claimed |= inside
            sel = np.nonzero(inside)[0]
            if len(sel):
                parts.append((to_ego(dpos[sel]), dopa[sel], *V.hist_to_eval(ctx["H_dyn"][rows[sel]], n_classes, M, tau_w)))
    centres = np.concatenate([p[0] for p in parts])
    return centres, np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]), np.concatenate(
        [p[3] for p in parts])


def b1_voxel_inputs(pred_file: Path, sample: dict, nusc) -> tuple:
    d = np.load(pred_file)
    lid = N.load_lidar(nusc, sample)
    xyz = lid["xyz"][d["scope_idx"]] @ sample["T_lidar_ego"][:3, :3].T + sample["T_lidar_ego"][:3, 3]
    lab = d["pred"]
    keep = lab < 16
    probs = np.zeros((int(keep.sum()), N_GT))
    probs[np.arange(len(probs)), lab[keep].astype(int) + 1] = 1.0
    return xyz[keep], np.ones(len(probs)), probs, np.ones(len(probs), bool)


def score_scene(scene: str, arm: str, nusc, args) -> dict:
    samples = N.scene_samples(nusc, scene)
    conf = np.zeros((N_GT, N_COLS), np.int64)
    geo = {"tp": 0, "fp": 0, "fn": 0}
    cache_hash = ""
    index = C.load_index(scene)
    hist = args.hist
    if args.points_arm is None:
        b3 = np.load(args.b3_dir / scene / args.hist_file)
        merged = np.load(args.merged_dir / scene / "merged.npz")
        M, _ = N.class_matrix(N.CLASS_DIR / "map_occ3d.yaml")
        opa = merged["static_opacities"]
        rows = np.nonzero(opa > 0.5)[0]
        H_dyn = b3[f"hist_{hist}_dynamic"]
        ctx = {"world_origin": np.asarray(merged["world_origin"], np.float64), "M": M, "tau_w": args.tau_w,
               "n_classes": int(b3["n_classes"]), "static_pos": merged["static_positions"][rows].astype(np.float64),
               "static_opa": opa[rows].astype(np.float64), "static_rows": rows, "H_static": b3[f"hist_{hist}_static"],
               "H_dyn": H_dyn, "readout_window": merged["readout_window"],
               "layers": {w: P.dynamic_layer(merged, w) for w in range(int(merged["n_windows"]))}}
        cache_hash = str(b3["cache_hash"])
    n = 0
    for k, s in enumerate(samples):
        if k % args.every:
            continue
        gt_path = OCC_ROOT / scene / s["sample_token"] / "labels.npz"
        if not gt_path.exists():
            continue
        lab = np.load(gt_path)
        if lab["semantics"].shape != SHAPE or lab["mask_camera"].shape != SHAPE:
            raise ValueError(f"{gt_path}: expected {SHAPE}, got {lab['semantics'].shape}")
        if args.points_arm is None:
            inputs = b3_voxel_inputs(k, s, index, ctx)
        else:
            pf = args.points_dir / args.points_arm / scene / f"{s['sample_token']}.npz"
            if not pf.exists():
                continue
            cache_hash = str(np.load(pf)["cache_hash"])
            inputs = b1_voxel_inputs(pf, s, nusc)
        label, occupied = voxelize(*inputs)
        c, g = score_voxels(label, occupied, lab["semantics"], lab["mask_camera"])
        conf += c
        for key in geo:
            geo[key] += g[key]
        n += 1
        print(f"{scene} k={k}: geometry IoU so far {100 * geo['tp'] / max(sum(geo.values()), 1):.1f}", flush=True)
    return {"arm": arm, "scene": scene, "cache_hash": cache_hash, "confusion": conf.tolist(), "geometry": geo,
            "n_samples": n}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    N.add_hist_args(ap)
    ap.add_argument("--points-arm", default=None,
                    help="voxelise the per-point files of this arm (B1) instead of the Gaussians")
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--b3-dir", type=Path, default=REPO / "outputs/gfm/b3")
    ap.add_argument("--merged-dir", type=Path, default=REPO / "outputs/gfm/merged")
    ap.add_argument("--points-dir", type=Path, default=REPO / "outputs/gfm/points")
    ap.add_argument("--out-dir", type=Path, default=REPO / "outputs/gfm/eval")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--summarize-only", action="store_true",
                    help="pool the per-scene JSONs already in <out>/<arm>/e_occ (after parallel per-scene runs)")
    args = ap.parse_args()
    nusc = None if args.summarize_only else N.load_nusc()
    args.arm = args.arm or args.points_arm or N.arm_name(args.hist_file, args.hist, args.tau_w)
    out = args.out_dir / args.arm / "e_occ"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for scene in read_scenes(args.scenes):
        if args.summarize_only:
            rec = json.loads((out / f"{scene}.json").read_text())
        else:
            rec = score_scene(scene, args.arm, nusc, args)
            (out / f"{scene}.json").write_text(
                json.dumps({**rec, "summary": summarize(rec["confusion"], rec["geometry"])}))
        records.append(rec)
    conf = np.sum([r["confusion"] for r in records], 0)
    geo = {k: sum(r["geometry"][k] for r in records) for k in ("tp", "fp", "fn")}
    summary = {"unit": "percentage points", "scenes": [r["scene"] for r in records], **summarize(conf, geo)}
    (args.out_dir / args.arm / "e_occ_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{args.arm} E-occ: geometry IoU {summary['geometry_iou']:.2f}, mIoU {summary['miou']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
