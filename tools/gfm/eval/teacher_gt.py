"""Teacher vs ground truth at LiDAR points: what SAM3 calls each nuScenes-lidarseg and Occ3D class.

Per keyframe sample, LIDAR_TOP points within 50 m (3D, from the LiDAR) are projected into the six keyframe cameras
(the cameras and frames of points.py). A point is read in the camera where it passes a LiDAR depth test and lies
nearest the image centre. Depth test, per camera: the minimum LiDAR depth in 8 x 8 native-pixel cells, min-filtered
over 3 x 3 cells; a point is visible if its depth is <= that minimum + max(0.5 m, 5 %). The SAM3 label is read at the
point's pixel in the cached sem.png (no mask = column 28).

Per scene, ``outputs/gfm/eval/teacher_gt/<cache dir name>/<scene>.json`` (``sam3_cache`` = class list v0 prompts,
``sam3_cache_v1`` = v1 prompts):
- ``lidarseg`` (17, 29): lidarseg eval class (16 = ignore) x SAM3 class (28 = no mask), point counts;
- ``occ3d`` (19, 29): Occ3D class of the voxel holding the point (17 = free, 18 = outside the grid or not
  ``mask_camera``) x SAM3 class;
- ``conf_teacher`` (16, 18): ``metrics.confusion`` of the SAM3 label mapped by map_nuscenes_lidarseg.yaml (no mask,
  or a class mapped to ignore = unknown). One keyframe and one camera per point, no vote over frames: not B1b;
- ``conf_lifted`` (16, 18), with ``--arm``: the lifted labels of the same points (``outputs/gfm/points/<arm>/``).

Ground truth describes the teacher here; it does not pick a threshold, a mapping or a teacher (plan v1 section 4.7).

    python tools/gfm/eval/teacher_gt.py --scenes tools/gfm/scenes/dev.txt tools/gfm/scenes/eval10.txt [--arm b3-own-tau1]
    python tools/gfm/eval/teacher_gt.py --report --scenes tools/gfm/scenes/dev.txt tools/gfm/scenes/eval10.txt
    (--cache /home1/irteam/data/gfm/sam3_cache for the v0 prompts; default: common.SAM3_CACHE)
"""

from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

import numpy as np
import yaml

from PIL import Image
from scipy.ndimage import minimum_filter


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.gfm import cameras as C
from tools.gfm.common import CLASS_LIST, REPO, SAM3_CACHE, read_scenes
from tools.gfm.eval import metrics
from tools.gfm.eval import nusc_io as N


OCC_ROOT = Path("/home1/irteam/data/occ3d/gts")
OUT_ROOT = REPO / "outputs/gfm/eval/teacher_gt"
NO_MASK = 28
CELL = 8
OCC_LO, OCC_VOXEL, OCC_SHAPE, OCC_OUT = np.array([-40.0, -40.0, -1.0]), 0.4, (200, 200, 16), 18


def visible(uv: np.ndarray, z: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    gw, gh = -(-wh[0] // CELL), -(-wh[1] // CELL)
    cx, cy = (uv[:, 0] // CELL).astype(np.int64), (uv[:, 1] // CELL).astype(np.int64)
    zmin = np.full((gh, gw), np.inf)
    np.minimum.at(zmin, (cy, cx), z)
    zn = minimum_filter(zmin, size=3, mode="constant", cval=np.inf)[cy, cx]
    return z <= zn + np.maximum(0.5, 0.05 * zn)


def read_teacher(pts: np.ndarray, rng: np.ndarray, cams: list[dict], scene: str, cache: Path) -> np.ndarray:
    """(n,) int: SAM3 class 0..27, NO_MASK, or -1 for points no camera reads."""
    lab, best = np.full(len(pts), -1, np.int64), np.full(len(pts), np.inf)
    for cam in cams:
        uv, z = N.project(pts, cam["c2w"], cam["K"])
        w, h = cam["wh"]
        idx = np.nonzero((z > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
                         & (rng <= N.MAX_RANGE_M))[0]
        idx = idx[visible(uv[idx], z[idx], (w, h))]
        cen = np.maximum(np.abs(uv[idx, 0] / w - 0.5), np.abs(uv[idx, 1] / h - 0.5))
        better = cen < best[idx]
        idx, cen = idx[better], cen[better]
        sem = np.asarray(Image.open(cache / scene / cam["name"] / str(cam["t_us"]) / "sem.png"))
        best[idx] = cen
        lab[idx] = sem[uv[idx, 1].astype(np.int64), uv[idx, 0].astype(np.int64)]
    lab[lab == 255] = NO_MASK
    return lab


def occ3d_at(xyz_lidar: np.ndarray, sample: dict) -> np.ndarray:
    T = sample["T_lidar_ego"]
    ijk = np.floor((xyz_lidar @ T[:3, :3].T + T[:3, 3] - OCC_LO) / OCC_VOXEL).astype(np.int64)
    ok = np.all((ijk >= 0) & (ijk < np.array(OCC_SHAPE)), axis=1)
    lab = np.load(OCC_ROOT / sample["scene"] / sample["sample_token"] / "labels.npz")
    out = np.full(len(ijk), OCC_OUT, np.int64)
    i, j, k = ijk[ok].T
    out[ok] = np.where(lab["mask_camera"][i, j, k].astype(bool), lab["semantics"][i, j, k], OCC_OUT)
    return out


def score_scene(scene: str, nusc, arm: str | None, cache: Path) -> dict:
    lut = N.lidarseg_lut(nusc)
    M, _ = N.class_matrix(N.CLASS_DIR / "map_nuscenes_lidarseg.yaml")
    to_eval = np.where(M.sum(1) > 0, M.argmax(1), metrics.PRED_UNKNOWN).astype(np.uint8)
    to_eval = np.append(to_eval, np.uint8(metrics.PRED_UNKNOWN))  # NO_MASK -> unknown
    index = C.load_index(scene)
    ls, oc = np.zeros((17, 29), np.int64), np.zeros((19, 29), np.int64)
    conf_t, conf_l = np.zeros((16, 18), np.int64), np.zeros((16, 18), np.int64)
    n_read = n_out_of_scope = 0
    for s in N.scene_samples(nusc, scene):
        s["scene"] = scene
        lid = N.load_lidar(nusc, s, lut)
        rng = np.linalg.norm(lid["xyz"], axis=1)
        cams = [{"name": c, "t_us": s["cams"][c][1], "c2w": C.native_c2w(index, c, s["cams"][c][1]),
                 "K": np.asarray(index["cameras"][c]["K"], np.float64),
                 "wh": tuple(int(v) for v in index["cameras"][c]["wh"])} for c in N.CAMERAS]
        lab = read_teacher(lid["xyz_global"] - index["_world_origin"], rng, cams, scene, cache)
        read = np.nonzero(lab >= 0)[0]
        t, gt = lab[read], lid["gt"][read].astype(np.int64)
        gt_row = np.where(gt == N.GT_IGNORE, 16, gt)
        np.add.at(ls, (gt_row, t), 1)
        np.add.at(oc, (occ3d_at(lid["xyz"][read], s), t), 1)
        conf_t += metrics.confusion(to_eval[t], lid["gt"][read])
        n_read += len(read)
        if arm is None:
            continue
        p = np.load(REPO / "outputs/gfm/points" / arm / scene / f"{s['sample_token']}.npz")
        full = np.full(len(lid["xyz"]), 253, np.uint8)  # 253 = not in the scorer's scope
        full[p["scope_idx"]] = p["pred"]
        lifted = full[read]
        n_out_of_scope += int(np.sum(lifted == 253))
        lifted[lifted == 253] = metrics.PRED_UNCOVERED
        conf_l += metrics.confusion(lifted, lid["gt"][read])
    return {"scene": scene, "arm": arm, "cache": str(cache), "n_read": n_read,
            "n_read_out_of_scorer_scope": n_out_of_scope, "lidarseg": ls.tolist(), "occ3d": oc.tolist(),
            "conf_teacher": conf_t.tolist(), "conf_lifted": None if arm is None else conf_l.tolist()}


def names() -> tuple[list[str], list[str], list[str]]:
    sam3 = [c["name"] for c in yaml.safe_load(CLASS_LIST.read_text())["classes"]]  # same names in v0 and v1
    ls = yaml.safe_load((N.CLASS_DIR / "map_nuscenes_lidarseg.yaml").read_text())["eval_classes"]
    occ = yaml.safe_load((N.CLASS_DIR / "map_occ3d.yaml").read_text())["eval_classes"]
    return sam3 + ["no SAM3 mask"], ls + ["(lidarseg ignore)"], occ + ["(outside grid / not camera-visible)"]


def report(scenes: list[str], splits: dict[str, list[str]], out: Path, fig_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    recs = {s: json.loads((out / f"{s}.json").read_text()) for s in scenes}
    lifted = all(r["conf_lifted"] is not None for r in recs.values())
    sam3, ls_names, occ_names = names()
    ls = sum(np.asarray(r["lidarseg"]) for r in recs.values())
    oc = sum(np.asarray(r["occ3d"]) for r in recs.values())
    M_ls, _ = N.class_matrix(N.CLASS_DIR / "map_nuscenes_lidarseg.yaml")
    M_oc, _ = N.class_matrix(N.CLASS_DIR / "map_occ3d.yaml")
    print(f"{sum(r['n_read'] for r in recs.values()):,} points read over {len(recs)} scenes "
          f"({sum(r['n_read_out_of_scorer_scope'] for r in recs.values())} outside the scorer's scope)\n")
    print(f"{'lidarseg class':20s} {'points':>9s} {'mapped ok':>9s} {'no mask':>8s}  SAM3 labels (share of points)")
    for g in range(16):
        row = ls[g]
        n = row.sum()
        ok = row[:28] @ M_ls[:, g]
        top = np.argsort(-row)[:4]
        tops = ", ".join(f"{sam3[c]} {100 * row[c] / n:.0f}" for c in top if row[c] / n >= 0.03)
        print(f"{ls_names[g]:20s} {n:9,d} {100 * ok / n:8.1f}% {100 * row[NO_MASK] / n:7.1f}%  {tops}")
    print("\nSame points, mIoU (percentage points; unknown = miss; covered-only in brackets):")
    for split, ss in splits.items():
        ct = sum(np.asarray(recs[s]["conf_teacher"]) for s in ss)
        line = (f"  {split:8s} SAM3 at the point, mapped: {metrics.miou(ct):5.1f} ({metrics.miou(ct, True):5.1f}), "
                f"coverage {metrics.coverage(ct):4.1f} %")
        if lifted:
            cl = sum(np.asarray(recs[s]["conf_lifted"]) for s in ss)
            line += (f"  |  lifted labels: {metrics.miou(cl):5.1f} ({metrics.miou(cl, True):5.1f}), "
                     f"coverage {metrics.coverage(cl):4.1f} %")
        print(line)
    it = metrics.per_class_iou(sum(np.asarray(r["conf_teacher"]) for r in recs.values()))
    if lifted:
        il = metrics.per_class_iou(sum(np.asarray(r["conf_lifted"]) for r in recs.values()))
        print("\n" + "  ".join(f"{ls_names[c]} {it[c]:.0f}/{il[c]:.0f}" for c in range(16)) + "   (IoU SAM3 / lifted)")
    else:
        print("\n" + "  ".join(f"{ls_names[c]} {it[c]:.0f}" for c in range(16)) + "   (IoU SAM3)")

    fig, axes = plt.subplots(1, 2, figsize=(24, 9.5), gridspec_kw={"width_ratios": [1, 1]})
    for ax, tab, rows, M, title in (
            (axes[0], ls[:16], ls_names[:16], M_ls, "nuScenes-lidarseg class of the LiDAR point"),
            (axes[1], oc[:18], occ_names[:18], M_oc, "Occ3D-nuScenes class of the voxel holding the LiDAR point")):
        share = tab / np.maximum(tab.sum(1, keepdims=True), 1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(share.shape[0]):
            for j in range(share.shape[1]):
                if share[i, j] >= 0.01:
                    ax.text(j, i, f"{100 * share[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if share[i, j] > 0.5 else "black")
            for j in np.nonzero(M[:, i])[0]:  # SAM3 classes the mapping sends to this row's class
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="orange", lw=1.6))
        ax.set_xticks(range(29), sam3, rotation=70, ha="right", fontsize=8)
        ax.set_yticks(range(len(rows)), [f"{r} ({tab[i].sum():,})" for i, r in enumerate(rows)], fontsize=8.5)
        ax.set_xlabel("SAM3 label at the point's pixel")
        ax.set_title(f"{title}\nvs the SAM3 label at that point (% of the row; orange = SAM3 classes mapped to the "
                     f"row's class)", fontsize=10)
    prompts = "one prompt per class (class list v0)" if out.name == "sam3_cache" else "prompts of class list v1"
    fig.suptitle(f"What SAM3 ({prompts}) calls each ground-truth class: LiDAR points seen by a camera, "
                 f"{len(recs)} nuScenes scenes, every keyframe", fontsize=12)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=110)
    print(f"\nwrote {fig_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="+", required=True, help="scene-list files")
    ap.add_argument("--arm", default=None, help="also score this arm's lifted labels at the same points")
    ap.add_argument("--cache", type=Path, default=SAM3_CACHE, help="SAM3 cache root")
    ap.add_argument("--report", action="store_true", help="pool the per-scene files, print tables, draw the figure")
    args = ap.parse_args()
    splits = {Path(f).stem: read_scenes(f) for f in args.scenes}
    scenes = [s for ss in splits.values() for s in ss]
    out = OUT_ROOT / args.cache.name
    if args.report:
        report(scenes, splits, out, REPO / f"outputs/gfm/vis/teacher_vs_gt_{args.cache.name}.png")
        return 0
    nusc = N.load_nusc()
    out.mkdir(parents=True, exist_ok=True)
    for s in scenes:
        rec = score_scene(s, nusc, args.arm, args.cache)
        (out / f"{s}.json").write_text(json.dumps(rec))
        print(f"{s}: {rec['n_read']:,} points read", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
