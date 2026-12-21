"""Side-by-side figures of one keyframe of one scene (G-05b): what each label source gives, in four views.

- ``images``: per camera (rows), the photo | B0's RGB render | SAM3 labels | B3 lifted labels (B-own, merged scene
  rendered) | B0's own 5-class head (rendered). The lifting frames include this keyframe, so column 4 shows how well
  the 3D labels reproduce their own teacher, not held-out accuracy (that is E-con).
- ``lidar``: LIDAR_TOP top-down, ego frame: nuScenes-lidarseg GT | B3 per-point prediction (``points.py`` files) |
  correct / wrong / unknown / uncovered.
- ``occ``: Occ3D-nuScenes, camera-visible voxels (``mask_camera``): GT | B3 voxelised (``e_occ.voxelize``) |
  geometry (TP / FP / FN); oblique 3D cubes (the GaussianFormer / SurroundOcc mayavi view, drawn with matplotlib:
  VTK cannot open a display on this machine) and top-down.
- ``bev``: static Gaussians top-down (highest Gaussian per 0.1 m cell, opacity > 0.5, -2.5..2.5 m around the ego
  height): B0 head (5 classes) | B3 B-own | B3 B-all | A4 (28 classes, grey = unknown).
- ``prompts``: the six cameras: photo | SAM3 labels from the class list v0 prompts | from the v1 prompts | pixels
  whose class changed. ``--scene all`` draws it for the middle keyframe of every dev + eval-10 scene, plus one overview
  of their front cameras (``outputs/gfm/vis/prompts_v0_v1_front_all_scenes.png``).
- ``coverage``: why the E-sem density readout leaves LiDAR points unlabelled (``eval/coverage.py`` causes): top-down,
  front camera and a side view with the static Gaussians' 1-sigma outlines; ``--scene all`` adds the pooled figure
  ``outputs/gfm/vis/coverage_why_unlabelled_all_scenes.png`` (causes by range and class, the misses' geometry).

    python tools/gfm/vis.py --scene scene-0925 --k 20 [--what images,lidar,occ,bev,prompts] [--arm b3-own-tau1]
    python tools/gfm/vis.py --scene all --what prompts
    python tools/gfm/vis.py --scene all --what coverage   (after eval/coverage.py on the 12 scenes)

Writes ``outputs/gfm/vis/<scene>/k<k>_<what>.png``. ``images`` needs a GPU (gsplat); the others run on the CPU.
"""

from __future__ import annotations

import sys

from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.gfm import gsplat_env  # noqa: F401  (gsplat JIT settings: must run before gsplat is imported)


# isort: split

import argparse
import json

import cv2
import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.patches import Patch

from tools.gfm import cameras as C
from tools.gfm.common import REPO, SAM3_CACHE, read_scenes
from tools.gfm.eval import nusc_io as N
from tools.gfm.lift_scene import UNKNOWN, argmax_labels


SAM3_CACHE_V0 = Path("/home1/irteam/data/gfm/sam3_cache")  # class list v0 prompts (one per class)
SAM3_CACHE_V1 = Path("/home1/irteam/data/gfm/sam3_cache_v1")  # class list v1 prompts (prompt lists)
SHOW_CAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
LIST = {  # class list v0 (28), index order
    "road": (255, 0, 255), "lane_marking": (255, 220, 0), "crosswalk_marking": (0, 255, 170),
    "curb": (205, 92, 92), "sidewalk": (75, 0, 75), "parking_area": (200, 120, 255), "terrain": (150, 240, 80),
    "vegetation": (0, 175, 0), "building": (230, 230, 250), "wall_or_fence": (180, 160, 140), "pole": (70, 70, 70),
    "traffic_sign": (0, 128, 128), "traffic_light": (250, 170, 30), "barrier": (255, 120, 50),
    "traffic_cone": (255, 240, 150), "car": (0, 150, 245), "truck": (160, 32, 240), "bus": (255, 255, 0),
    "trailer": (135, 60, 0), "construction_vehicle": (0, 255, 255), "motorcycle": (200, 180, 0),
    "bicycle": (255, 192, 203), "pedestrian": (255, 0, 0), "other_vehicle": (70, 70, 180), "animal": (139, 69, 19),
    "debris": (100, 60, 60), "sky": (135, 206, 235), "traffic_island": (190, 150, 100)}
# nuScenes-lidarseg 16 / Occ3D 17 (+ free): the standard palette of the Occ3D / SurroundOcc visualisers
OCC = {"others": (0, 0, 0), "barrier": (255, 120, 50), "bicycle": (255, 192, 203), "bus": (255, 255, 0),
       "car": (0, 150, 245), "construction_vehicle": (0, 255, 255), "motorcycle": (200, 180, 0),
       "pedestrian": (255, 0, 0), "traffic_cone": (255, 240, 150), "trailer": (135, 60, 0), "truck": (160, 32, 240),
       "driveable_surface": (255, 0, 255), "other_flat": (139, 137, 137), "sidewalk": (75, 0, 75),
       "terrain": (150, 240, 80), "manmade": (230, 230, 250), "vegetation": (0, 175, 0)}
B0 = {"OTHERS": (150, 150, 150), "EGO": (0, 0, 0), "SKY": (135, 206, 235), "ROAD": (255, 0, 255),
      "MOVABLE": (0, 150, 245)}
GREY_UNKNOWN, NO_MASK, EMPTY = (205, 205, 205), (45, 45, 45), (0, 0, 0)
LIST_NAMES, OCC_NAMES, B0_NAMES = list(LIST), list(OCC), list(B0)


def lut(palette: dict, extra: dict) -> np.ndarray:
    """(256, 3) uint8 colour table: palette entries at 0.., ``extra`` {index: rgb} on top."""
    t = np.zeros((256, 3), np.uint8)
    t[:len(palette)] = list(palette.values())
    for i, c in extra.items():
        t[i] = c
    return t


LIST_LUT = lut(LIST, {UNKNOWN: GREY_UNKNOWN, 255: NO_MASK})
OCC_LUT = lut(OCC, {18: GREY_UNKNOWN})
B0_LUT = lut(B0, {})


def legend(fig, palette: dict, present, extra: list[tuple[str, tuple]], ncol: int = 10) -> None:
    items = [Patch(color=np.array(palette[n]) / 255, label=n) for i, n in enumerate(palette) if i in present]
    items += [Patch(color=np.array(c) / 255, label=n) for n, c in extra]
    fig.legend(handles=items, loc="lower center", ncol=ncol, fontsize=7, frameon=False)


def labels_chunked(H, n_classes: int, chunk: int = 2_000_000) -> np.ndarray:
    return np.concatenate([argmax_labels(H[i:i + chunk], n_classes) for i in range(0, len(H), chunk)])


def keyframe_cameras(merged, k: int) -> tuple[int, list[tuple[str, int]]]:
    """Read-out window of keyframe k and every camera's frame there (as ``e_con.first_readout_frames``)."""
    w = int(merged["readout_window"][k])
    pos = k - int(merged["windows_start"][w])
    cams, ts = merged[f"w{w}_camera"].astype(str), merged[f"w{w}_timestamps_us"]
    ref_t = np.sort(ts[cams == cams[0]])[pos]
    return w, [(c, int(ts[cams == c][np.abs(ts[cams == c] - ref_t).argmin()])) for c in SHOW_CAMS]


def fig_images(scene: str, k: int, out: Path, scale: float = 0.3) -> None:
    import torch

    from tools.gfm.eval.e_con import render_labels
    from tools.gfm.lift import GaussianSet, Rasterizer, _visible, dynamic_at
    from tools.gfm.lift_scene import merged_dynamic, merged_static

    dev = torch.device("cuda")
    merged = np.load(REPO / "outputs/gfm/merged" / scene / "merged.npz")
    b3 = np.load(REPO / "outputs/gfm/b3" / scene / "b3.npz")
    index = C.load_index(scene)
    w, frames = keyframe_cameras(merged, k)
    static = merged_static(merged, dev)
    srgb = torch.as_tensor(merged["static_rgb"], device=dev).float()
    lab_s = torch.as_tensor(labels_chunked(b3["hist_own_static"], 28).astype(np.int64), device=dev)
    b0_s = torch.as_tensor(merged["static_semantic"].astype(np.int64), device=dev)
    layer = merged_dynamic(merged, dev, w)
    rows = np.nonzero(merged["dyn_window_id"] == w)[0]
    lab_d = torch.as_tensor(labels_chunked(b3["hist_own_dynamic"][rows], 28).astype(np.int64), device=dev)
    drgb = torch.as_tensor(merged["dyn_rgb"][rows], device=dev).float()
    rast = Rasterizer()
    cols = ["Camera photo", "Feed-forward Gaussians, rendered colour", "SAM3 text-prompted masks (28 classes)",
            "SAM3 labels lifted onto the Gaussians, rendered", "Model's own semantic head (5 classes), rendered"]
    fig, axes = plt.subplots(len(frames), 5, figsize=(5 * 3.2, len(frames) * 1.95))
    present = set()
    for r, (cam, t) in enumerate(frames):
        camera = C.native_camera(index, cam, t)
        vis = _visible(static, camera, True)
        g = static.subset(vis)
        lab, b0, rgb = lab_s[vis], b0_s[vis], srgb[vis]
        if layer is not None:
            d = dynamic_at(layer, t)
            dv = _visible(d, camera, True)
            d = d.subset(dv)
            g = GaussianSet(*(torch.cat([a, b]) for a, b in zip(
                (g.positions, g.quats, g.scales, g.opacities), (d.positions, d.quats, d.scales, d.opacities))))
            lab, rgb = torch.cat([lab, lab_d[dv]]), torch.cat([rgb, drgb[dv]])
            b0 = torch.cat([b0, torch.full((len(dv),), B0_NAMES.index("MOVABLE"), device=dev)])
        lab = torch.where(lab == UNKNOWN, torch.full_like(lab, 28), lab)
        with torch.no_grad():
            img_rgb, _ = rast(g, rgb.clamp(0, 1), camera)
        pred, alpha = render_labels(rast, g, lab, 29, camera)
        pred = pred.cpu().numpy().astype(np.int64)
        pred = np.where(pred == 28, UNKNOWN, pred)
        lifted = LIST_LUT[pred]
        lifted[alpha.cpu().numpy() < 0.5] = EMPTY
        p0, a0 = render_labels(rast, g, b0, 5, camera)
        head = B0_LUT[p0.cpu().numpy()]
        head[a0.cpu().numpy() < 0.5] = EMPTY
        photo = cv2.cvtColor(cv2.imread(next(f["img"] for f in index["frames"][cam] if f["t_us"] == t)), cv2.COLOR_BGR2RGB)
        sem = cv2.imread(str(SAM3_CACHE / scene / cam / str(t) / "sem.png"), cv2.IMREAD_UNCHANGED)
        teacher = LIST_LUT[sem]
        teacher[C.native_ego_mask(index, cam)] = EMPTY
        present |= set(np.unique(sem).tolist()) | set(np.unique(pred).tolist())
        panels = [photo, (img_rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), teacher, lifted, head]
        for c, im in enumerate(panels):
            wh = (round(im.shape[1] * scale), round(im.shape[0] * scale))
            ax = axes[r, c]
            ax.imshow(cv2.resize(im, wh, interpolation=cv2.INTER_AREA if c < 2 else cv2.INTER_NEAREST))
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
            if c == 0:
                ax.set_ylabel(cam.replace("CAM_", ""), fontsize=8)
    fig.suptitle(f"{scene}, keyframe {k}: the six cameras, with the reconstruction and three sources of semantic labels",
                 fontsize=11)
    legend(fig, LIST, present, [("unlabelled Gaussian (too little label evidence)", GREY_UNKNOWN),
                                ("no SAM3 mask", NO_MASK), ("no Gaussian / ego vehicle", EMPTY)] + [(f"semantic head: {n.lower()}", B0[n]) for n in ("OTHERS", "ROAD", "MOVABLE")], ncol=8)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.95, bottom=0.08, wspace=0.02, hspace=0.04)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def _ego(points_lidar: np.ndarray, sample: dict) -> np.ndarray:
    T = sample["T_lidar_ego"]
    return points_lidar @ T[:3, :3].T + T[:3, 3]


def fig_lidar(scene: str, k: int, arm: str, nusc, out: Path) -> None:
    from tools.gfm.eval import metrics

    sample = N.scene_samples(nusc, scene)[k]
    lid = N.load_lidar(nusc, sample, N.lidarseg_lut(nusc))
    f = np.load(REPO / "outputs/gfm/points" / arm / scene / f"{sample['sample_token']}.npz")
    idx, pred = f["scope_idx"], f["pred"]
    xyz, gt = _ego(lid["xyz"], sample), lid["gt"]
    conf = metrics.confusion(pred, gt[idx])
    lidar_lut = lut({n: OCC[n] for n in OCC_NAMES[1:]}, {254: GREY_UNKNOWN, 255: (255, 150, 200)})
    full = np.full(len(xyz), 253, np.int64)
    full[idx] = pred
    lidar_lut[253] = (240, 240, 240)
    status = np.full(len(xyz), 0, np.int64)  # 0 out of scope, 1 correct, 2 wrong, 3 unknown, 4 uncovered, 5 ignore
    s = np.where(pred == 255, 4, np.where(pred == 254, 3, np.where(pred == gt[idx], 1, 2)))
    status[idx] = np.where(gt[idx] == 255, 5, s)
    st_col = np.array([(225, 225, 225), (40, 170, 40), (230, 30, 30), GREY_UNKNOWN, (255, 150, 200), (225, 225, 225)])
    gt_col = lidar_lut[np.where(gt == 255, 253, gt)]
    titles = [f"LiDAR ground truth, nuScenes-lidarseg\n({len(xyz):,} points)",
              f"Lifted SAM3 labels voted onto LiDAR points\n({len(idx):,} seen by a camera; mIoU {metrics.miou(conf):.1f})",
              f"Correct / wrong / unlabelled per point\n(labelled {metrics.coverage(conf):.1f} % of points seen)"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 7.0))
    for ax, col, title in zip(axes, (gt_col, lidar_lut[full], st_col[status]), titles):
        order = np.argsort(status == 0)[::-1] if ax is not axes[0] else np.arange(len(xyz))
        ax.scatter(-xyz[order, 1], xyz[order, 0], c=col[order] / 255, s=0.6, linewidths=0)
        ax.set_xlim(-50, 50), ax.set_ylim(-50, 50), ax.set_aspect("equal")
        ax.set_title(title, fontsize=10), ax.tick_params(labelsize=7)
        ax.plot(0, 0, marker="^", color="k", ms=6)
    present = set(np.unique(gt).tolist()) | set(np.unique(pred).tolist())
    legend(fig, {n: OCC[n] for n in OCC_NAMES[1:]}, present,
           [("unlabelled: a Gaussian near, but no labelled density at the point", GREY_UNKNOWN),
            ("unlabelled: no Gaussian near", (255, 150, 200)),
            ("not seen by a camera / beyond 50 m / no GT", (225, 225, 225)),
            ("correct", (40, 170, 40)), ("wrong", (230, 30, 30))], ncol=11)
    fig.suptitle(f"{scene}, keyframe {k}: LiDAR points seen from above, ego frame (forward = up), metres", fontsize=11)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.84, bottom=0.12, wspace=0.12)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def fig_occ(scene: str, k: int, nusc, out: Path, hist: str = "own", tau_w: float = 1.0) -> None:
    from tools.gfm.eval import e_occ
    from tools.gfm.eval import points as P

    sample = N.scene_samples(nusc, scene)[k]
    gt_lab = np.load(e_occ.OCC_ROOT / scene / sample["sample_token"] / "labels.npz")
    sem, mask = gt_lab["semantics"], gt_lab["mask_camera"].astype(bool)
    b3 = np.load(REPO / "outputs/gfm/b3" / scene / "b3.npz")
    merged = np.load(REPO / "outputs/gfm/merged" / scene / "merged.npz")
    M, _ = N.class_matrix(N.CLASS_DIR / "map_occ3d.yaml")
    opa = merged["static_opacities"]
    rows = np.nonzero(opa > 0.5)[0]
    ctx = {"world_origin": np.asarray(merged["world_origin"], np.float64), "M": M, "tau_w": tau_w,
           "n_classes": int(b3["n_classes"]), "static_pos": merged["static_positions"][rows].astype(np.float64),
           "static_opa": opa[rows].astype(np.float64), "static_rows": rows, "H_static": b3[f"hist_{hist}_static"],
           "H_dyn": b3[f"hist_{hist}_dynamic"], "readout_window": merged["readout_window"],
           "layers": {w: P.dynamic_layer(merged, w) for w in range(int(merged["n_windows"]))}}
    pred, occupied = e_occ.voxelize(*e_occ.b3_voxel_inputs(k, sample, C.load_index(scene), ctx))
    gt_occ = (sem != e_occ.FREE) & mask
    pr_occ = occupied & mask
    tp, fp, fn = gt_occ & pr_occ, pr_occ & ~gt_occ, gt_occ & ~pr_occ
    geo = np.zeros(e_occ.SHAPE, np.int64)
    geo[tp], geo[fp], geo[fn] = 1, 2, 3
    geo_lut = np.array([(0, 0, 0), (90, 90, 90), (230, 30, 30), (30, 90, 230)], np.uint8)
    vols = [(gt_occ, OCC_LUT[np.where(gt_occ, sem, 0)], "Occ3D-nuScenes ground truth (camera-visible voxels)"),
            (pr_occ, OCC_LUT[np.where(pr_occ, pred, 0)], "Gaussians (opacity > 0.5) with lifted SAM3 labels, voxelised"),
            (gt_occ | pr_occ, geo_lut[geo], f"Occupied in both / only Gaussians / only ground truth\nIoU {100 * tp.sum() / max((gt_occ | pr_occ).sum(), 1):.1f} % (TP {tp.sum():,} / FP {fp.sum():,} / FN {fn.sum():,})")]
    fig = plt.figure(figsize=(18, 10.5))
    centre = e_occ.LO + e_occ.VOXEL * 0.5
    for c, (occ, col, title) in enumerate(vols):
        i, j, l = np.nonzero(occ)
        x, y, z = (centre[0] + e_occ.VOXEL * i, centre[1] + e_occ.VOXEL * j, centre[2] + e_occ.VOXEL * l)
        ax = fig.add_subplot(2, 3, c + 1, projection="3d")
        shade = (0.75 + 0.25 * (l / 15.0))[:, None]
        ax.scatter(x, y, z, c=np.clip(col[i, j, l] / 255 * shade, 0, 1), marker="s", s=2.2, linewidths=0,
                   depthshade=False)
        ax.view_init(elev=38, azim=200)
        ax.set_xlim(-40, 40), ax.set_ylim(-40, 40), ax.set_zlim(-1, 5.4)
        ax.set_box_aspect((1, 1, 0.12), zoom=1.45), ax.set_axis_off()
        ax.set_title(title, fontsize=10)
        top = np.where(occ.any(2), occ.shape[2] - 1 - np.argmax(occ[:, :, ::-1], axis=2), -1)  # highest occupied
        img = np.full(occ.shape[:2] + (3,), 255, np.uint8)
        ii, jj = np.nonzero(top >= 0)
        img[ii, jj] = col[ii, jj, top[ii, jj]]
        ax2 = fig.add_subplot(2, 3, c + 4)
        ax2.imshow(img[::-1, ::-1], extent=(-40, 40, -40, 40))  # rows = x (forward up), cols = y (left at left)
        ax2.plot(0, 0, marker="^", color="k", ms=6)
        ax2.set_title("seen from above (highest occupied voxel)", fontsize=9), ax2.tick_params(labelsize=7)
    present = set(np.unique(sem[gt_occ]).tolist()) | set(np.unique(pred[pr_occ]).tolist())
    legend(fig, OCC, present, [("occupied, unlabelled", GREY_UNKNOWN), ("occupied in both", (90, 90, 90)),
                               ("occupied only by Gaussians", (230, 30, 30)),
                               ("occupied only in ground truth", (30, 90, 230))], ncol=10)
    fig.suptitle(f"{scene}, keyframe {k}: 3D occupancy, 80 x 80 x 6.4 m around the ego vehicle in 0.4 m voxels",
                 fontsize=11)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.94, bottom=0.08, wspace=0.05, hspace=0.08)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def fig_bev(scene: str, k: int, out: Path, half: float = 40.0, res: float = 0.1) -> None:
    merged = np.load(REPO / "outputs/gfm/merged" / scene / "merged.npz")
    index = C.load_index(scene)
    _, frames = keyframe_cameras(merged, k)
    T = C.ego_pose(index, dict(frames)["CAM_FRONT"])
    R, t = T[:3, :3], T[:3, 3] - index["_world_origin"]
    pos = merged["static_positions"].astype(np.float64)
    near = np.nonzero((np.abs(pos[:, 0] - t[0]) < half * 1.5) & (np.abs(pos[:, 1] - t[1]) < half * 1.5))[0]
    e = (pos[near] - t) @ R
    keep = ((np.abs(e[:, 0]) < half) & (np.abs(e[:, 1]) < half) & (e[:, 2] > -2.5) & (e[:, 2] < 2.5)
            & (merged["static_opacities"][near] > 0.5))
    rows, e = near[keep], e[keep]
    n = int(2 * half / res)
    lin = np.floor((half - e[:, 0]) / res).astype(np.int64) * n + np.floor((half - e[:, 1]) / res).astype(np.int64)
    order = np.lexsort((e[:, 2], lin))
    last = np.r_[np.nonzero(np.diff(lin[order]))[0], len(order) - 1]
    top_rows, top_cells = rows[order[last]], lin[order[last]]
    b3 = np.load(REPO / "outputs/gfm/b3" / scene / "b3.npz")
    a4 = np.load(REPO / "outputs/gfm/b3" / scene / "a4.npz")
    panels = [("Model's own semantic head (5 classes)", B0_LUT[merged["static_semantic"][top_rows]], None)]
    for title, src, key in (("SAM3 labels lifted, each window from its own images", b3, "hist_own_static"),
                            ("SAM3 labels lifted from every image of the log", b3, "hist_all_static"),
                            ("SAM3 label of each Gaussian's own source pixel", a4, "hist_own_static")):
        lab = argmax_labels(src[key][top_rows], 28)  # one histogram decompressed at a time
        panels.append((f"{title}\n(unlabelled: {np.mean(lab == UNKNOWN) * 100:.0f} % of cells)", LIST_LUT[lab], lab))
    fig, axes = plt.subplots(1, 4, figsize=(22, 7.0))
    present = set()
    for ax, (title, col, lab) in zip(axes, panels):
        img = np.full((n * n, 3), 255, np.uint8)
        img[top_cells] = col
        ax.imshow(img.reshape(n, n, 3), extent=(-half, half, -half, half))
        ax.plot(0, 0, marker="^", color="k", ms=6)
        ax.set_title(title, fontsize=10), ax.tick_params(labelsize=7)
        if lab is not None:
            present |= set(np.unique(lab).tolist())
    legend(fig, LIST, present, [("unlabelled Gaussian", GREY_UNKNOWN)] + [(f"semantic head: {n.lower()}", B0[n]) for n in ("OTHERS", "ROAD", "MOVABLE")], ncol=11)
    fig.suptitle(f"{scene}, keyframe {k}: static Gaussians seen from above, coloured by semantic label (highest "
                 f"Gaussian per {res} m cell, opacity > 0.5, within 2.5 m of ego height; forward = up)", fontsize=11)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.84, bottom=0.12, wspace=0.08)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def keyframe_images(index: dict, k: int) -> list[tuple[str, int, str]]:
    """(camera, t_us, image path) of keyframe k (the k-th '/samples/' image of each camera, in time order)."""
    out = []
    for cam in SHOW_CAMS:
        kf = sorted((int(f["t_us"]), f["img"]) for f in index["frames"][cam] if "/samples/" in f["img"])
        out.append((cam, *kf[k]))
    return out


def n_keyframes(scene: str) -> int:
    index = C.load_index(scene)
    return min(sum("/samples/" in f["img"] for f in index["frames"][c]) for c in SHOW_CAMS)


def _prompt_panels(index: dict, scene: str, cam: str, t: int, img: str, scale: float) -> tuple[list, float, set]:
    """Photo, v0 labels, v1 labels, changed pixels (v1 colour on a dimmed grey photo); changed share; classes seen."""
    photo = cv2.cvtColor(cv2.imread(img), cv2.COLOR_BGR2RGB)
    sems = [cv2.imread(str(root / scene / cam / str(t) / "sem.png"), cv2.IMREAD_UNCHANGED)
            for root in (SAM3_CACHE_V0, SAM3_CACHE_V1)]
    ego = C.native_ego_mask(index, cam)
    maps = []
    for sem in sems:
        m = LIST_LUT[sem]
        m[ego] = EMPTY
        maps.append(m)
    changed = (sems[0] != sems[1]) & ~ego
    grey = (0.35 * cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)).astype(np.uint8)
    diff = np.repeat(grey[..., None], 3, 2)
    diff[changed] = maps[1][changed]
    wh = (round(photo.shape[1] * scale), round(photo.shape[0] * scale))
    panels = [cv2.resize(photo, wh, interpolation=cv2.INTER_AREA)]
    panels += [cv2.resize(p, wh, interpolation=cv2.INTER_NEAREST) for p in (*maps, diff)]
    present = set(np.unique(sems[0][~ego]).tolist()) | set(np.unique(sems[1][~ego]).tolist())
    return panels, float(changed.sum() / max(1, (~ego).sum())), present


PROMPT_ROWS = ("Camera image", "SAM3, one prompt per class (class list v0)", "SAM3, prompt lists (class list v1)",
               "Pixels whose class changed, in their v1 class")
PROMPT_EXTRA = [("no SAM3 mask", NO_MASK), ("ego vehicle", EMPTY)]


def fig_prompts(scene: str, k: int, out: Path, scale: float = 0.25) -> None:
    """The six cameras of keyframe k: photo | SAM3 labels from the v0 prompts | from the v1 prompts | changed pixels."""
    index = C.load_index(scene)
    frames = keyframe_images(index, k)
    fig, axes = plt.subplots(4, len(frames), figsize=(len(frames) * 3.3, 4 * 1.95 + 0.9))
    present = set()
    for c, (cam, t, img) in enumerate(frames):
        panels, share, seen = _prompt_panels(index, scene, cam, t, img, scale)
        present |= seen
        for r, im in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(cam.replace("CAM_", ""), fontsize=9)
            if c == 0:
                ax.set_ylabel(PROMPT_ROWS[r].replace(", ", ",\n", 1), fontsize=7.5)
            if r == 3:
                ax.text(0.01, 0.97, f"{100 * share:.0f} % of pixels changed", transform=ax.transAxes, fontsize=7,
                        va="top", color="white")
    fig.suptitle(f"{scene}, keyframe {k} of {n_keyframes(scene)} (the middle one): SAM3 labels from the v0 prompts "
                 f"vs the v1 prompts, all six cameras", fontsize=11)
    legend(fig, LIST, present, PROMPT_EXTRA, ncol=10)
    fig.subplots_adjust(left=0.035, right=0.995, top=0.93, bottom=0.1, wspace=0.02, hspace=0.04)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_prompts_overview(scenes: list[str], out: Path, cam: str = "CAM_FRONT", scale: float = 0.25) -> None:
    """One row per scene, its middle keyframe's front camera: photo | v0 labels | v1 labels | changed pixels."""
    fig, axes = plt.subplots(len(scenes), 4, figsize=(4 * 3.3, len(scenes) * 1.9 + 1.1))
    present = set()
    for r, scene in enumerate(scenes):
        index = C.load_index(scene)
        k = n_keyframes(scene) // 2
        _, t, img = next(f for f in keyframe_images(index, k) if f[0] == cam)
        panels, share, seen = _prompt_panels(index, scene, cam, t, img, scale)
        present |= seen
        for c, im in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(PROMPT_ROWS[c], fontsize=8.5)
            if c == 0:
                ax.set_ylabel(f"{scene}\nkeyframe {k}", fontsize=8)
            if c == 3:
                ax.text(0.01, 0.97, f"{100 * share:.0f} % changed", transform=ax.transAxes, fontsize=7, va="top",
                        color="white")
    fig.suptitle(f"SAM3 labels from the v0 prompts vs the v1 prompts: front camera at the middle keyframe of each of "
                 f"the {len(scenes)} scenes", fontsize=11)
    legend(fig, LIST, present, PROMPT_EXTRA, ncol=8)
    fig.subplots_adjust(left=0.06, right=0.995, top=1 - 1.0 / fig.get_figheight(),
                        bottom=0.9 / fig.get_figheight(), wspace=0.02, hspace=0.04)
    fig.savefig(out, dpi=120)
    plt.close(fig)


# Causes of eval/coverage.py (index = coverage.CATS), drawn in COVER_ORDER; colours = categorical slots 1-6 of the
# dataviz palette in that order (validated, light mode; the rare ignored-class cause last, slot 6).
COVER = [("labelled: a labelled Gaussian's density reaches the point", "#257de0"),
         ("labelled Gaussians reach it, but only with classes lidarseg ignores", "#008a17"),
         ("a labelled Gaussian's centre is within 0.3 m, but its density at the point is ~0", "#f47230"),
         ("only unlabelled Gaussians within 0.3 m", "#00b894"),
         ("no Gaussian within 0.3 m; a labelled one 0.3-1 m away", "#f2a600"),
         ("no labelled Gaussian within 1 m", "#ee7fac")]
COVER_ORDER = (0, 2, 3, 4, 5, 1)
INK, INK_2, OUT_SCOPE = "#1f1f1f", "#6b6b6b", "#d9d9d9"


def _slope(samples: list[dict]) -> tuple[float, float]:
    """|mean pitch| (deg) of the ego poses and the height change that pitch implies along the path (m). nuScenes' own
    ego z is 0; since 2026-12-05 the poses read here carry this height (``tools/index_export/pitch_z.py``)."""
    R = np.array([s["T_ego_global"][:3, :3] for s in samples])
    pitch = np.degrees(np.arcsin(-R[:, 2, 0]))
    xy = np.array([s["T_ego_global"][:2, 3] for s in samples])
    dh = np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1) * np.sin(np.radians(pitch[:-1])))
    return abs(float(pitch.mean())), abs(float(dh))


def _cover_rgb() -> np.ndarray:
    from matplotlib.colors import to_rgb

    return np.array([to_rgb(c) for _, c in COVER])


def _cover_legend(fig, present, extra=(), ncol: int = 3) -> None:
    items = [Patch(color=COVER[i][1], label=COVER[i][0]) for i in COVER_ORDER if i in present]
    items += [Patch(color=c, label=n) for n, c in extra]
    fig.legend(handles=items, loc="lower center", ncol=ncol, fontsize=8, frameon=False)


def fig_coverage(scene: str, k: int, nusc, out: Path, arm: str = "b3-own-tau1") -> None:
    """One keyframe: LiDAR points by cause, top-down and in the front camera, and a side view of the road ahead with
    the static Gaussians' 1-sigma ellipses."""
    from matplotlib.collections import EllipseCollection

    from tools.gfm.eval import vote as V
    from tools.gfm.eval.points import sample_cameras

    cov = np.load(REPO / "outputs/gfm/eval" / arm / "coverage" / f"{scene}.npz")
    if f"k{k}_cat" not in cov.files:
        raise ValueError(f"{scene}: keyframe {k} not in the coverage file ({cov['keyframes'].tolist()})")
    scope, cat = cov[f"k{k}_scope"], cov[f"k{k}_cat"].astype(np.int64)
    sample = N.scene_samples(nusc, scene)[k]
    lid = N.load_lidar(nusc, sample)
    merged = np.load(REPO / "outputs/gfm/merged" / scene / "merged.npz")
    origin = np.asarray(merged["world_origin"], np.float64)
    rgb = _cover_rgb()
    xyz = _ego(lid["xyz"], sample)
    full = np.full(len(xyz), -1)
    full[scope] = cat
    fig = plt.figure(figsize=(17, 11.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1, 1.6], hspace=0.22, wspace=0.08)

    ax = fig.add_subplot(gs[0, 0])
    o = np.argsort(full, kind="stable")
    ax.scatter(-xyz[o, 1], xyz[o, 0], s=0.7, linewidths=0,
               c=np.where(full[o, None] < 0, np.array([0.85, 0.85, 0.85]), rgb[np.maximum(full[o], 0)]))
    ax.plot(0, 0, marker="^", color=INK, ms=6)
    ax.add_patch(plt.Rectangle((-0.25, 2), 0.5, 38, fill=False, ec=INK, lw=0.8, ls="--"))
    ax.set_xlim(-50, 50), ax.set_ylim(-50, 50), ax.set_aspect("equal"), ax.tick_params(labelsize=7)
    ax.set_title(f"From above, ego frame (forward = up, metres); grey = not seen by a camera or beyond 50 m.\n"
                 f"Labelled {100 * np.mean(cat == 0):.0f} % of the {len(scope):,} points a camera sees. "
                 f"Dashed box: the strip shown from the side below", fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    index = C.load_index(scene)
    cam = next(c for c in sample_cameras(index, sample) if c["name"] == "CAM_FRONT")
    photo = cv2.imread(next(f["img"] for f in index["frames"]["CAM_FRONT"] if f["t_us"] == cam["t_us"]))
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    ax.imshow(np.repeat((0.45 * grey + 110).astype(np.uint8)[..., None], 3, 2))
    uv, z = N.project(lid["xyz_global"][scope] - origin, cam["c2w"], cam["K"])
    w, h = cam["wh"]
    inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    o = np.nonzero(inside)[0][np.argsort(cat[inside], kind="stable")]
    ax.scatter(uv[o, 0], uv[o, 1], s=4, linewidths=0, c=rgb[cat[o]])
    ax.set_xlim(0, w), ax.set_ylim(h, 0), ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f"The same points in the front camera: labelled {100 * np.mean(cat[inside] == 0):.0f} % of the "
                 f"{inside.sum():,} it sees", fontsize=9)

    ax = fig.add_subplot(gs[1, :])
    strip = (np.abs(xyz[:, 1]) < 0.25) & (xyz[:, 0] > 2) & (xyz[:, 0] < 40)
    T = np.linalg.inv(sample["T_ego_global"])
    pos = np.asarray(merged["static_positions"], np.float64) + origin
    ge = pos @ T[:3, :3].T + T[:3, 3]
    sel = np.nonzero((np.abs(ge[:, 1]) < 0.25) & (ge[:, 0] > 2) & (ge[:, 0] < 40) & (ge[:, 2] > -1.5)
                     & (ge[:, 2] < 3) & (merged["static_opacities"] > 0.05))[0]
    R = V.quat_to_rotmat(np.asarray(merged["static_quats"][sel], np.float64))
    S = np.einsum("nij,nj,nkj->nik", R, np.asarray(merged["static_scales"][sel], np.float64) ** 2, R)
    Se = np.einsum("ij,njk,lk->nil", T[:3, :3], S, T[:3, :3])[:, [0, 2]][:, :, [0, 2]]
    lam, vec = np.linalg.eigh(Se)
    ang = np.degrees(np.arctan2(vec[:, 1, 1], vec[:, 0, 1]))
    zs = np.concatenate([xyz[strip, 2], ge[sel, 2]])
    zlo, zhi = np.percentile(zs, 0.5) - 0.3, np.percentile(zs, 99.5) + 0.3
    wid = merged["static_window_id"][sel]
    samples = N.scene_samples(nusc, scene)
    starts = [int(x) for x in merged["windows_start"]] + [len(samples)]
    greys = ("#3a3a3a", "#9a9a9a", "#6b6b6b", "#c4c4c4", "#555555")
    for j, w in enumerate(np.unique(wid)):
        m = wid == w
        ax.add_collection(EllipseCollection(2 * np.sqrt(lam[m, 1]), 2 * np.sqrt(lam[m, 0]), ang[m], units="xy",
                                            offsets=ge[sel][m][:, [0, 2]], offset_transform=ax.transData,
                                            facecolors="none", edgecolors=greys[j % len(greys)], linewidths=0.5))
        k0, k1 = starts[w], starts[w + 1] - 1
        ex = [(samples[kk]["T_ego_global"][:3, 3] @ T[:3, :3].T + T[:3, 3])[0] for kk in (k0, k1)]
        far = ge[sel][m]
        far = far[far[:, 0] >= np.percentile(far[:, 0], 97)]
        ax.text(min(far[:, 0].mean(), 39), min(np.median(far[:, 2]) + 0.12, zhi - 0.3),
                f"window {w}: keyframes {k0}-{k1},\nego at {ex[0]:+.0f} to {ex[1]:+.0f} m",
                fontsize=8, color=INK, ha="right", va="bottom")
    in_scope = strip & (full >= 0)
    ax.scatter(xyz[strip & (full < 0), 0], xyz[strip & (full < 0), 2], s=10, c=OUT_SCOPE, linewidths=0)
    ax.scatter(xyz[in_scope, 0], xyz[in_scope, 2], s=14, c=rgb[full[in_scope]], linewidths=0.4, edgecolors="white")
    ax.set_xlim(2, 40), ax.set_ylim(zlo, zhi)
    ax.set_xlabel("metres ahead of the ego vehicle", fontsize=8), ax.set_ylabel("height, metres", fontsize=8)
    ax.tick_params(labelsize=7)
    pitch, dh = _slope(samples)
    ax.set_title(f"Side view of the strip 0.25 m either side of the ego's forward axis (vertical scale exaggerated): "
                 f"this keyframe's LiDAR points by cause, and the 1-sigma outline of every static Gaussian centred in "
                 f"the strip ({len(sel):,}),\nshaded by the window (8 keyframes) that predicted it. Ego heights from pitch "
                 f"integration (nuScenes' own are 0); this scene's mean pitch of {pitch:.1f} deg implies {dh:.1f} m of "
                 f"height change along its path", fontsize=9)
    _cover_legend(fig, set(np.unique(cat).tolist()), [("not seen by a camera / beyond 50 m", OUT_SCOPE)])
    fig.suptitle(f"{scene}, keyframe {k}: why the lifted labels leave LiDAR points unlabelled (density readout within "
                 f"0.3 m, as scored)", fontsize=12)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.91, bottom=0.11)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def _stacked(ax, labels: list[str], counts: np.ndarray, show: list[int]) -> None:
    """Horizontal 100 % bars, one per row of ``counts`` (rows x causes), 2 px white gaps, % labels on wide segments."""
    from matplotlib.colors import to_rgb

    share = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    y = np.arange(len(labels))[::-1]
    left = np.zeros(len(labels))
    for i in show:
        ax.barh(y, 100 * share[:, i], left=left, height=0.7, color=COVER[i][1], edgecolor="white", linewidth=1)
        lum = np.dot(to_rgb(COVER[i][1]), (0.299, 0.587, 0.114))
        for yy, l, s in zip(y, left, 100 * share[:, i]):
            if s >= 6:
                ax.text(l + s / 2, yy, f"{s:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if lum < 0.55 else INK)
        left += 100 * share[:, i]
    ax.set_yticks(y, labels, fontsize=8), ax.set_xlim(0, 100), ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("share of the LiDAR points a camera sees, %", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_coverage_pooled(scenes: list[str], out: Path, arm: str = "b3-own-tau1") -> None:
    """All scenes pooled: causes by range and by lidarseg class; what a 'density ~0' miss looks like."""
    root = REPO / "outputs/gfm/eval" / arm / "coverage"
    recs = [json.loads((root / f"{s}.json").read_text()) for s in scenes]
    by_range = np.sum([r["counts_by_range"] for r in recs], 0)
    by_gt = np.sum([r["counts_by_gt_class"] for r in recs], 0)
    miss = {k: [] for k in ("off_thin", "s_thin", "m_thin", "m_inplane", "dz", "gt", "range")}
    for s in scenes:
        z = np.load(root / f"{s}.npz")
        for k, v in miss.items():
            v.append(z[f"miss_{k}"])
    miss = {k: np.concatenate(v) for k, v in miss.items()}
    show = [i for i in COVER_ORDER if by_range[:, i].sum() > 0]
    n = by_range.sum()
    fig = plt.figure(figsize=(21, 11.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 0.8, 1.1], hspace=0.45, wspace=0.42)

    ax = fig.add_subplot(gs[0, 1])
    nusc = N.load_nusc()
    slope = np.array([_slope(N.scene_samples(nusc, s)) for s in scenes])
    share = np.array([100 * np.sum(r["counts_by_range"], 0)[0] / np.sum(r["counts_by_range"]) for r in recs])
    ax.scatter(slope[:, 0], share, s=40, color=COVER[0][1], edgecolors="white", linewidths=1.5, zorder=3)
    for (x, _), yv, sc in zip(slope, share, scenes):
        ax.annotate(sc.replace("scene-", ""), (x, yv), xytext=(5, 2), textcoords="offset points", fontsize=7, color=INK)
    rank = lambda v: np.argsort(np.argsort(v))
    rho = np.corrcoef(rank(slope[:, 0]), rank(share))[0, 1]
    ax.set_xlabel("|mean pitch| of the ego poses over the scene, degrees", fontsize=8)
    ax.set_ylabel("labelled share of the points a camera sees, %", fontsize=8)
    ax.tick_params(labelsize=7), ax.grid(color="#ececec", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"Per scene: labelled share against slope (rank correlation {rho:.2f}).\nEgo heights from pitch "
                 f"integration; nuScenes' own z = 0 placed sloped\nwindows metres off in height (G-05b before "
                 f"2026-12-05)", fontsize=9, loc="left")

    ax = fig.add_subplot(gs[0, 0])
    rows = [f"{lo}-{hi} m ({c.sum():,})" for (lo, hi), c in zip(recs[0]["range_bins"], by_range)]
    _stacked(ax, ["all ranges " + f"({n:,})"] + rows, np.vstack([by_range.sum(0), by_range]), show)
    unl = 1 - by_range[:, 0] / by_range.sum(1)
    ax.set_title(f"By distance from the LiDAR: unlabelled {100 * unl[0]:.0f} % at 0-10 m and {100 * unl[-1]:.0f} % "
                 f"at 30-50 m;\nnear the car most misses are 'density ~0' (orange)", fontsize=9, loc="left")

    ax = fig.add_subplot(gs[:, 2])
    order = np.argsort(-by_gt.sum(1))
    order = order[by_gt[order].sum(1) > 0]
    _stacked(ax, [f"{OCC_NAMES[1 + i]} ({by_gt[i].sum():,})" for i in order], by_gt[order], show)
    ax.set_title("By nuScenes-lidarseg class of the point\n(ground truth, used here only to group the points)",
                 fontsize=9, loc="left")

    ax = fig.add_subplot(gs[1, :2])
    bins = np.logspace(-5, 0, 76)
    ax.hist(np.clip(miss["off_thin"], 1e-5, 1), bins=bins, histtype="step", lw=2, color=COVER[2][1])
    ax.hist(np.clip(miss["s_thin"], 1e-5, 1), bins=bins, histtype="step", lw=2, color=INK_2)
    ax.set_xscale("log"), ax.tick_params(labelsize=7)
    ax.set_xlabel("metres (log scale; values below 0.01 mm are counted in the first bin)", fontsize=8)
    ax.set_ylabel("points", fontsize=8)
    mo, ms = np.median(miss["off_thin"]), np.median(miss["s_thin"])
    ax.axvline(mo, color=COVER[2][1], lw=1, ls="--"), ax.axvline(ms, color=INK_2, lw=1, ls="--")
    ax.text(mo * 1.1, ax.get_ylim()[1] * 0.92, f"point's distance from the\nGaussian's plane, median {100 * mo:.1f} cm",
            fontsize=8, color=INK, va="top")
    ax.text(ms * 0.9, ax.get_ylim()[1] * 0.92, f"Gaussian's half-thickness\n(1 sigma), median {100 * ms:.1f} cm",
            fontsize=8, color=INK, va="top", ha="right")
    plane, edge = miss["m_thin"] >= 6, miss["m_inplane"] >= 6
    road = miss["gt"] == OCC_NAMES.index("driveable_surface") - 1
    ax.set_title(f"The {len(miss['off_thin']):,} 'density ~0' points (orange), each against its nearest Gaussian in "
                 f"sigma units: a thin, small disc.\nThe point is > 6 sigma beyond the disc's edge for "
                 f"{100 * np.mean(edge & ~plane):.0f} %, off its plane for {100 * np.mean(plane & ~edge):.0f} %, both "
                 f"for {100 * np.mean(plane & edge):.0f} % (density < 1e-8 needs ~6 sigma).\nOn driveable surface the "
                 f"point is a median {100 * -np.median(miss['dz'][road]):.0f} cm below that Gaussian's centre",
                 fontsize=9, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    _cover_legend(fig, set(show), ncol=3)
    fig.suptitle(f"Why the lifted labels leave LiDAR points unlabelled: {len(scenes)} scenes (dev + eval-10), every "
                 f"8th keyframe and the middle one, {n:,} points", fontsize=12)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.1)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--what", default="images,lidar,occ,bev")
    ap.add_argument("--arm", default="b3-own-tau1")
    args = ap.parse_args()
    what = args.what.split(",")
    scenes = sorted(read_scenes(str(REPO / "tools/gfm/scenes/dev.txt")) +
                    read_scenes(str(REPO / "tools/gfm/scenes/eval10.txt")))
    if args.scene == "all" and what == ["coverage"]:
        nusc = N.load_nusc()
        for scene in scenes:
            k = n_keyframes(scene) // 2
            (REPO / "outputs/gfm/vis" / scene).mkdir(parents=True, exist_ok=True)
            fig_coverage(scene, k, nusc, REPO / "outputs/gfm/vis" / scene / f"k{k:02d}_coverage.png", args.arm)
            print(f"wrote {scene} k{k:02d}_coverage.png", flush=True)
        fig_coverage_pooled(scenes, REPO / "outputs/gfm/vis/coverage_why_unlabelled_all_scenes.png", args.arm)
        print("wrote coverage_why_unlabelled_all_scenes.png")
        return 0
    if args.scene == "all" and what == ["prompts"]:
        for scene in scenes:
            k = n_keyframes(scene) // 2
            (REPO / "outputs/gfm/vis" / scene).mkdir(parents=True, exist_ok=True)
            fig_prompts(scene, k, REPO / "outputs/gfm/vis" / scene / f"k{k:02d}_prompts.png")
            print(f"wrote {scene} k{k:02d}_prompts.png", flush=True)
        fig_prompts_overview(scenes, REPO / "outputs/gfm/vis/prompts_v0_v1_front_all_scenes.png")
        print("wrote prompts_v0_v1_front_all_scenes.png")
        return 0
    out = REPO / "outputs/gfm/vis" / args.scene
    out.mkdir(parents=True, exist_ok=True)
    nusc = N.load_nusc() if {"lidar", "occ", "coverage"} & set(what) else None
    for w in what:
        path = out / f"k{args.k:02d}_{w}.png"
        if w == "images":
            fig_images(args.scene, args.k, path)
        elif w == "lidar":
            fig_lidar(args.scene, args.k, args.arm, nusc, path)
        elif w == "occ":
            fig_occ(args.scene, args.k, nusc, path)
        elif w == "bev":
            fig_bev(args.scene, args.k, path)
        elif w == "prompts":
            fig_prompts(args.scene, args.k, path)
        elif w == "coverage":
            fig_coverage(args.scene, args.k, nusc, path, args.arm)
        print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
