"""E-con (G-05b plan Step 6): cross-window consistency of the lifted labels, B3 only. GPU (gsplat, 32 channels).

Per scene and window w < last: window w's *full* exported Gaussian set (static + its dynamic layer at the target's
timestamp), labelled by its own histograms (``b3.npz`` ``own_w{w}_label`` / ``own_w{w}_dyn_label``, 254 = unknown), is
rendered into the cameras of window w+1's first read-out keyframe (a frame not among window w's lifting frames;
asserted). Each pixel takes the argmax of the rendered one-hot class channels (28 classes + one unknown channel);
alpha < 0.5 -> ``sky``; argmax on the unknown channel is a miss. Pixel GT = that frame's SAM3 map (``sem.png``,
255 = no mask, dropped) with the native ego mask excluded.

- **Static pixels** (primary): GT class not movable. Pooled confusion over windows, cameras and the scene; mIoU with
  unknown a miss, covered-only mIoU, per-class IoU.
- **Movable** (extrapolation, reported separately): the window's dynamic Gaussians are past their last keyframe and
  faded at the next window's time. GT movable pixels: recall of movable classes (``movable_recall``) and the share
  left unknown.
- **B0 head alongside**: B0's own 5-class labels (PLY ``semantic_class``; dynamic Gaussians = MOVABLE) rendered the
  same way (alpha < 0.5 -> SKY) and scored in the 5-class space against the SAM3 map folded into it
  (``B0_OF_LIST``: road / lane_marking / crosswalk_marking -> ROAD, sky -> SKY, vehicles, pedestrian, animal ->
  MOVABLE, everything else OTHERS; pixels GT-movable are dropped, EGO is a wrong-class column), and the lifted
  labels folded into the same space.

``MOVABLE_LIST`` (movable for the static / movable split): car, truck, bus, trailer, construction_vehicle,
motorcycle, bicycle, pedestrian, other_vehicle, animal.

    python tools/gfm/eval/e_con.py [--hist-file b3.npz] [--tau-w 1] --scenes tools/gfm/scenes/eval10.txt [--scale 0.5]
"""

from __future__ import annotations

import sys

from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.gfm import gsplat_env  # noqa: F401  (gsplat JIT settings: must run before gsplat is imported)


# isort: split

import argparse
import json
import time

import cv2
import numpy as np
import torch
import yaml

from tools.gfm import cameras as C
from tools.gfm.common import CLASS_LIST, REPO, SAM3_CACHE, chunk_plys, read_scenes
from tools.gfm.eval import metrics
from tools.gfm.eval import nusc_io as N
from tools.gfm.lift import GaussianSet, LiftCamera, Rasterizer, dynamic_at, load_dynamic, load_ply


NAMES = [c["name"] for c in yaml.safe_load(CLASS_LIST.read_text())["classes"]]
N_LIST = len(NAMES)
SKY = NAMES.index("sky")
MOVABLE_LIST = ("car", "truck", "bus", "trailer", "construction_vehicle", "motorcycle", "bicycle", "pedestrian",
                "other_vehicle", "animal")
ROAD_LIST = ("road", "lane_marking", "crosswalk_marking")
B0_OTHERS, B0_EGO, B0_SKY, B0_ROAD, B0_MOVABLE = range(5)
B0_OF_LIST = np.array([B0_ROAD if n in ROAD_LIST else B0_SKY if n == "sky" else B0_MOVABLE if n in MOVABLE_LIST
                       else B0_OTHERS for n in NAMES], np.int64)
IS_MOVABLE = np.array([n in MOVABLE_LIST for n in NAMES])
UNKNOWN_LABEL = 254
ALPHA_MIN = 0.5


def confusion_gpu(gt: torch.Tensor, pred: torch.Tensor, n_gt: int, n_cols: int) -> np.ndarray:
    return torch.bincount(gt * n_cols + pred, minlength=n_gt * n_cols).reshape(n_gt, n_cols).cpu().numpy()


def first_readout_frames(merged, w: int) -> list[tuple[str, int]]:
    """(camera, t_us) of every camera at the first read-out keyframe of window ``w``, from the window's own frames."""
    k = int(merged["readout"][merged["readout_window"] == w][0])
    pos = k - int(merged["windows_start"][w])
    cams, ts = merged[f"w{w}_camera"].astype(str), merged[f"w{w}_timestamps_us"]
    ref = cams[0]
    ref_t = np.sort(ts[cams == ref])[pos]
    out = []
    for cam in N.CAMERAS:
        t = ts[cams == cam]
        out.append((cam, int(t[np.abs(t - ref_t).argmin()])))
    return out


def render_labels(rast: Rasterizer, g: GaussianSet, label: torch.Tensor, n_ch: int, camera: LiftCamera) -> tuple:
    """Per-pixel argmax over ``n_ch`` one-hot channels and alpha."""
    colors = torch.nn.functional.one_hot(label.long(), 32).float()
    with torch.no_grad():
        out, alpha = rast(g, colors, camera)
    return out[..., :n_ch].argmax(-1), alpha[..., 0]


def score_frame(rast, g_lift, lab_lift, g_b0, lab_b0, camera, gt, ego, acc, device) -> None:
    """Accumulate the confusions of one target frame into ``acc``."""
    unk = N_LIST  # the unknown channel
    pred, alpha = render_labels(rast, g_lift, lab_lift, N_LIST + 1, camera)
    pred[alpha < ALPHA_MIN] = SKY
    pred_b0, alpha_b0 = render_labels(rast, g_b0, lab_b0, 5, camera)
    pred_b0[alpha_b0 < ALPHA_MIN] = B0_SKY
    gt = torch.as_tensor(gt, device=device).long()
    valid = (gt != 255) & ~torch.as_tensor(ego, device=device)
    mov = torch.as_tensor(IS_MOVABLE, device=device)[gt.clamp(max=N_LIST - 1)]
    static, movable = valid & ~mov, valid & mov
    acc["static"] += confusion_gpu(gt[static], pred[static], N_LIST, N_LIST + 1)
    acc["movable"] += confusion_gpu(gt[movable], pred[movable], N_LIST, N_LIST + 1)
    b0_of_list = torch.as_tensor(B0_OF_LIST, device=device)
    gt5 = b0_of_list[gt.clamp(max=N_LIST - 1)]
    pred5 = torch.where(pred == unk, torch.full_like(pred, 5), b0_of_list[pred.clamp(max=N_LIST - 1)])
    acc["static_5_lifted"] += confusion_gpu(gt5[static], pred5[static], 5, 6)
    acc["static_5_b0"] += confusion_gpu(gt5[static], pred_b0[static], 5, 6)
    acc["n_pixels_static"] += int(static.sum())
    acc["n_pixels_movable"] += int(movable.sum())


def summarize(acc: dict) -> dict:
    s = acc["static"]
    mov = acc["movable"]
    is_mov = np.nonzero(IS_MOVABLE)[0]
    mrow = mov.sum(1)
    out = {
        "unit": "percentage points",
        "static": {"miou": metrics.miou(s), "miou_covered_only": metrics.miou(s, True), "coverage": metrics.coverage(s),
                   "per_class_iou": {n: (None if np.isnan(v) else float(v))
                                     for n, v in zip(NAMES, metrics.per_class_iou(s))},
                   "n_pixels": int(acc["n_pixels_static"])},
        "movable_extrapolation": {
            "n_pixels": int(acc["n_pixels_movable"]),
            "movable_recall": float(100.0 * mov[:, is_mov].sum() / max(mrow.sum(), 1)),
            "unknown_share": float(100.0 * mov[:, N_LIST].sum() / max(mrow.sum(), 1)),
            "note": "window w's dynamic Gaussians are past their last keyframe at the next window's time"},
        "shared_5_class_static": {
            "classes_scored": ["OTHERS", "SKY", "ROAD"],
            "lifted": {"miou": metrics.miou(acc["static_5_lifted"]),
                       "miou_covered_only": metrics.miou(acc["static_5_lifted"], True)},
            "b0_head": {"miou": metrics.miou(acc["static_5_b0"]),
                        "miou_covered_only": metrics.miou(acc["static_5_b0"], True)},
            "per_class_iou_lifted": [None if np.isnan(v) else float(v) for v in metrics.per_class_iou(
                acc["static_5_lifted"])],
            "per_class_iou_b0": [None if np.isnan(v) else float(v) for v in metrics.per_class_iou(acc["static_5_b0"])]},
    }
    return out


def new_acc() -> dict:
    return {"static": np.zeros((N_LIST, N_LIST + 1), np.int64), "movable": np.zeros((N_LIST, N_LIST + 1), np.int64),
            "static_5_lifted": np.zeros((5, 6), np.int64), "static_5_b0": np.zeros((5, 6), np.int64),
            "n_pixels_static": 0, "n_pixels_movable": 0}


def to_gaussians(static: GaussianSet, dynamic, t_us: int) -> GaussianSet:
    """static + the dynamic layer at ``t_us`` as one GaussianSet (dynamic rows last)."""
    if dynamic is None:
        return static
    d = dynamic_at(dynamic, t_us)
    return GaussianSet(*(torch.cat([a, b]) for a, b in zip((static.positions, static.quats, static.scales, static.opacities),
                                                           (d.positions, d.quats, d.scales, d.opacities))))


def score_scene(scene: str, args, device: torch.device, rast: Rasterizer, log=print) -> dict:
    b3 = np.load(args.b3_dir / scene / args.hist_file)
    if args.hist != "own":
        raise ValueError("E-con renders the full window's own labels (own_w{i}_label); the 'all' pass has none")
    if abs(float(b3["tau_w"]) - args.tau_w) > 1e-9:
        raise ValueError(f"{args.hist_file} has own_w{{i}}_label baked at tau_w={float(b3['tau_w'])}; the full-window "
                         f"histograms are not stored, so --tau-w {args.tau_w} cannot be re-applied (re-run lift_scene)")
    merged = dict(np.load(args.merged_dir / scene / "merged.npz"))
    index = C.load_index(scene)
    plys = chunk_plys(args.export_dir, scene)
    ego = {c: C.native_ego_mask(index, c) for c in N.CAMERAS}
    n_w = int(merged["n_windows"])
    acc, missing, frames = new_acc(), [], []
    t0 = time.time()
    for w in range(n_w - 1):
        static = load_ply(plys[w], device)
        dynamic = load_dynamic(plys[w].with_suffix(".dynamic.npz"), device)
        lab_s = torch.as_tensor(b3[f"own_w{w}_label"].astype(np.int64), device=device)
        lab_d = b3[f"own_w{w}_dyn_label"] if f"own_w{w}_dyn_label" in b3 else np.zeros(0, np.uint8)
        lab_d = torch.as_tensor(lab_d.astype(np.int64), device=device)
        own_t = {(str(c), int(t)) for c, t in zip(merged[f"w{w}_camera"], merged[f"w{w}_timestamps_us"])}
        for cam, t in first_readout_frames(merged, w + 1):
            if (cam, t) in own_t:
                raise AssertionError(f"{scene}: target frame {cam} {t} is a lifting frame of window {w}")
            path = args.cache / scene / cam / str(t) / "sem.png"
            gt = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if gt is None:
                missing.append(str(path))
                continue
            camera = C.native_camera(index, cam, t)
            if args.scale != 1.0:
                s = args.scale
                w_, h_ = (round(v * s) for v in camera.wh)
                camera = LiftCamera(c2w=camera.c2w, K=np.diag([s, s, 1.0]) @ camera.K, wh=(w_, h_), t_us=t, name=cam)
                ys = np.minimum(((np.arange(h_) + 0.5) / s).astype(int), gt.shape[0] - 1)
                xs = np.minimum(((np.arange(w_) + 0.5) / s).astype(int), gt.shape[1] - 1)
                gt = gt[np.ix_(ys, xs)]
                ego_c = ego[cam][np.ix_(ys, xs)]
            else:
                ego_c = ego[cam]
            g = to_gaussians(static, dynamic, t)
            lab_lift = torch.cat([lab_s, lab_d]) if dynamic is not None else lab_s
            lab_lift = torch.where(lab_lift == UNKNOWN_LABEL, torch.full_like(lab_lift, N_LIST), lab_lift)
            b0 = torch.cat([static.semantic, torch.full((len(g) - len(static),), B0_MOVABLE, device=device)]).long()
            score_frame(rast, g, lab_lift, g, b0, camera, gt, ego_c, acc, device)
            frames.append([scene, cam, str(t)])
        del static, dynamic, g
        torch.cuda.empty_cache()
        log(f"{scene} window {w}: {time.time() - t0:.0f} s, static mIoU so far {metrics.miou(acc['static']):.2f}",
            flush=True)
    return {"scene": scene, "cache_hash": str(b3["cache_hash"]), "frames": frames, "scale": args.scale,
            "n_frames_missing": len(missing), "missing": missing[:20], "summary": summarize(acc),
            "confusions": {k: v.tolist() for k, v in acc.items() if hasattr(v, "tolist")}, **{
                k: v for k, v in acc.items() if k.startswith("n_pixels")}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--b3-dir", type=Path, default=REPO / "outputs/gfm/b3")
    N.add_hist_args(ap)
    ap.add_argument("--merged-dir", type=Path, default=REPO / "outputs/gfm/merged")
    ap.add_argument("--export-dir", type=Path, default=REPO / "outputs/gfm/b0_export")
    ap.add_argument("--cache", type=Path, default=SAM3_CACHE)
    ap.add_argument("--out-dir", type=Path, default=REPO / "outputs/gfm/eval")
    ap.add_argument("--scale", type=float, default=1.0, help="render + score at this fraction of native resolution")
    args = ap.parse_args()
    device = torch.device("cuda")
    rast = Rasterizer()
    arm = args.arm or N.arm_name(args.hist_file, args.hist, args.tau_w)
    out = args.out_dir / arm / "e_con"
    out.mkdir(parents=True, exist_ok=True)
    pooled = new_acc()
    for scene in read_scenes(args.scenes):
        rec = score_scene(scene, args, device, rast)
        (out / f"{scene}.json").write_text(json.dumps(rec))
        for k in pooled:
            pooled[k] = pooled[k] + (np.asarray(rec["confusions"][k]) if k in rec["confusions"] else rec[k])
        st = rec["summary"]["static"]
        print(f"{scene}: static mIoU {st['miou']:.2f} (covered-only {st['miou_covered_only']:.2f}); "
              f"missing frames {rec['n_frames_missing']}", flush=True)
    (args.out_dir / arm / "e_con_summary.json").write_text(json.dumps(summarize(pooled), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
