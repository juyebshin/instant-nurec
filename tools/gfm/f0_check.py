"""Like-for-like check of the replayed B0 against F0 (G-05b plan Step 1c; catches a depth-scale or crop error).

F0 (PMT ``inurec_road_run.py --offroad`` + ``inurec_road_prune.py``) is a road + ground subset of the same checkpoint
on the same keyframe windows: ROAD, plus OTHERS whose world normal z > 0.9. The same subset is selected from our
replayed static set (``merge_replay.py``), and F0's Gaussians are compared with ours two ways:

- primary, per-pixel pairing (no renderer): F0 stores each Gaussian's frame and camera; its pixel is recovered by
  projecting the centre with F0's K (``crop_K``) under F0's ray convention (j - cx), where centres land on integer
  pixels; ours comes from Step 1b's source attribution. Pairs share (keyframe t_us, camera, row, col); per pair the
  ratio of ray distances ours / F0.
- cross-check: the expected depth of both subsets rendered into every context camera (F0's brought into PLY world:
  RoGS world -> nuScenes global with F0's ``ref_pose``, then - ``world_origin``); ratio on pixels where both alphas
  exceed 0.5.

Gate: |median ratio - 1| <= 1 % in the 0-10 and 10-20 m bins and <= 2 % at 20-30 m, bins by F0's distance. The
paired check is binding; the rendered cross-check is reported on the same bins and a miss is recorded, not gated (user
decision 2026-12-04: scene-0002 render 0-10 m 1.0102, its cause the network's distances under F0's PMT crop/resize).
Counts and IQR are reported, not gated.

    python tools/gfm/f0_check.py --scenes scene-0002,scene-0315
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys

from pathlib import Path

import numpy as np
import torch

from scipy.spatial.transform import Rotation


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.gfm.common import REPO, read_scenes


F0_DIR = Path("/home1/irteam/workspace/PseudoMapTrainer/RoGS/output/inurec_road/ffcgv_geo_nusc")
W, H = 504, 280
ROAD, OTHERS = 3, 0
OFFROAD_NZ = 0.9
BINS = ((0.0, 10.0, 0.01), (10.0, 20.0, 0.01), (20.0, 30.0, 0.02))  # (lo, hi, max |median - 1|)


def crop_K(K, w, h):
    """F0's K after its centre crop to W:H and resize (PMT ``inurec_road_prune.crop_K``, copied)."""
    K = np.asarray(K, np.float64).copy()
    cw, ch = (int(round(h * W / H)), h) if w * H >= h * W else (w, int(round(w * H / W)))  # noqa: RUF046  (verbatim F0)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    sx, sy = W / cw, H / ch
    K[0, 2] = (K[0, 2] - x0 + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] - y0 + 0.5) * sy - 0.5
    K[0, 0] *= sx
    K[0, 1] *= sx
    K[1, 1] *= sy
    return K


def t_us_of(img: str) -> int:
    return int(Path(img).stem.rsplit("__", 1)[1])


def bin_stats(ratio: np.ndarray, dist_f0: np.ndarray) -> list[dict]:
    out = []
    for lo, hi, tol in BINS:
        m = (dist_f0 >= lo) & (dist_f0 < hi) & np.isfinite(ratio)
        r = ratio[m]
        med = float(np.median(r)) if len(r) else float("nan")
        q1, q3 = (float(x) for x in np.quantile(r, [0.25, 0.75])) if len(r) else (float("nan"),) * 2
        out.append({"bin_m": [lo, hi], "n": int(m.sum()), "median": med, "iqr": [q1, q3], "tol": tol,
                    "pass": bool(len(r) > 0 and abs(med - 1) <= tol)})
    return out


def f0_pixels(f0: dict, req: dict) -> dict:
    """Per F0 Gaussian: keyframe t_us, camera, pixel (row, col) in F0's grid and the fractional offsets."""
    frame, cam = f0["frame"].astype(int), f0["cam"].astype(int)
    xyz = f0["xyz"].astype(np.float64)
    n = len(xyz)
    row, col = np.zeros(n, np.int32), np.zeros(n, np.int32)
    off = np.zeros((n, 2))
    dist = np.zeros(n)
    t_us = np.zeros(n, np.int64)
    sizes = {}
    for f in np.unique(frame):
        for v in np.unique(cam[frame == f]):
            m = np.nonzero((frame == f) & (cam == v))[0]
            view = req["frames"][f]["views"][v]
            if view["img"] not in sizes:
                from PIL import Image

                sizes[view["img"]] = Image.open(view["img"]).size
            K = crop_K(view["K"], *sizes[view["img"]])
            c2w = np.asarray(view["c2w"], np.float64)
            pc = (xyz[m] - c2w[:3, 3]) @ c2w[:3, :3]
            u = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 1] * pc[:, 1] / pc[:, 2] + K[0, 2]
            vv = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
            col[m], row[m] = np.round(u), np.round(vv)
            off[m, 0], off[m, 1] = np.abs(u - np.round(u)), np.abs(vv - np.round(vv))
            dist[m] = np.linalg.norm(xyz[m] - c2w[:3, 3], axis=1)
            t_us[m] = t_us_of(view["img"])
    names = np.asarray(req["camera_names"])[cam]
    return {"t_us": t_us, "cam": names, "row": row, "col": col, "offset": off, "dist": dist}


def ours_subset(merged: dict) -> np.ndarray:
    sem = merged["static_semantic"].astype(int)
    if "static_normals" not in merged:
        raise ValueError("merged.npz has no static normals: the export PLY lacks nx / ny / nz")
    nz = merged["static_normals"][:, 2]
    return (sem == ROAD) | ((sem == OTHERS) & (nz > OFFROAD_NZ))


def pair_check(merged: dict, sel: np.ndarray, f0: dict, fp: dict) -> dict:
    ok = sel & merged["static_src_confirmed"]
    n_w = int(merged["n_windows"])
    c2w_src = np.zeros((int(ok.sum()), 4, 4))
    views, wids = merged["static_src_view"][ok].astype(int), merged["static_window_id"][ok].astype(int)
    for wi in range(n_w):
        m = wids == wi
        c2w_src[m] = merged[f"w{wi}_c2w"][views[m]]
    pos = merged["static_positions"][ok].astype(np.float64)
    d_ours = np.linalg.norm(pos - c2w_src[:, :3, 3], axis=1)
    key_ours = {(int(t), str(c), int(r), int(cc)): i for i, (t, c, r, cc) in enumerate(zip(
        merged["static_src_t_us"][ok], merged["static_src_cam"][ok], merged["static_src_row"][ok],
        merged["static_src_col"][ok]))}
    io, i0 = [], []
    for j, k in enumerate(zip(fp["t_us"], fp["cam"], fp["row"], fp["col"])):
        i = key_ours.get((int(k[0]), str(k[1]), int(k[2]), int(k[3])))
        if i is not None:
            io.append(i)
            i0.append(j)
    io, i0 = np.asarray(io, int), np.asarray(i0, int)
    ratio = d_ours[io] / fp["dist"][i0]
    return {"n_ours_subset": int(ok.sum()), "n_f0": len(fp["dist"]), "n_pairs": len(io),
            "f0_offset_px_p99": [float(x) for x in np.quantile(fp["offset"], 0.99, axis=0)],
            "bins": bin_stats(ratio, fp["dist"][i0])}


def render_check(merged: dict, sel: np.ndarray, f0: dict, req: dict, device: torch.device) -> dict:
    from tools.gfm.lift import GaussianSet, LiftCamera, Rasterizer

    origin = merged["world_origin"]
    ref = np.asarray(req["ref_pose"], np.float64)
    xyz = f0["xyz"].astype(np.float64) @ ref[:3, :3].T + ref[:3, 3] - origin
    rot = Rotation.from_matrix(ref[:3, :3]) * Rotation.from_quat(f0["rot_wxyz"].astype(np.float64)[:, [1, 2, 3, 0]])
    q = rot.as_quat()[:, [3, 0, 1, 2]]
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)
    g_f0 = GaussianSet(positions=t(xyz), quats=torch.nn.functional.normalize(t(q), dim=-1),
                       scales=t(f0["scale"].astype(np.float32)), opacities=t(f0["opacity"].astype(np.float32)))
    g_ours = GaussianSet(positions=t(merged["static_positions"][sel]), quats=t(merged["static_quats"][sel]),
                         scales=t(merged["static_scales"][sel]), opacities=t(merged["static_opacities"][sel]))
    rast = Rasterizer()
    ratios, dists = [], []
    for wi in range(int(merged["n_windows"])):
        for c2w, K, wh, tt in zip(merged[f"w{wi}_c2w"], merged[f"w{wi}_K"], merged[f"w{wi}_wh"],
                                  merged[f"w{wi}_timestamps_us"]):
            cam = LiftCamera(c2w=c2w, K=K, wh=tuple(int(x) for x in wh), t_us=int(tt))
            outs = []
            with torch.no_grad():
                for g in (g_ours, g_f0):
                    out, alpha = rast(g, torch.zeros(len(g), 3, device=device), cam, render_mode="RGB-d")
                    outs.append((out[..., 3] / alpha[..., 0].clamp_min(1e-6), alpha[..., 0]))
            m = (outs[0][1] > 0.5) & (outs[1][1] > 0.5)
            ratios.append((outs[0][0][m] / outs[1][0][m]).cpu().numpy())
            dists.append(outs[1][0][m].cpu().numpy())
    ratio, dist = np.concatenate(ratios), np.concatenate(dists)
    return {"n_pixels": len(ratio), "bins": bin_stats(ratio, dist)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", required=True)
    parser.add_argument("--merged-dir", type=Path, default=REPO / "outputs/gfm/merged")
    args = parser.parse_args()
    device = torch.device("cuda")
    failed = 0
    for scene in read_scenes(args.scenes):
        merged = dict(np.load(args.merged_dir / scene / "merged.npz"))
        f0 = dict(np.load(F0_DIR / scene / "pruned" / "road_gaussians.npz"))
        with open(F0_DIR / scene / "pruned" / "requests.pkl", "rb") as fh:
            req = pickle.load(fh)
        sel = ours_subset(merged)
        fp = f0_pixels(f0, req)
        res = {"scene": scene, "pairs": pair_check(merged, sel, f0, fp),
               "render": render_check(merged, sel, f0, req, device)}
        ok = all(b["pass"] for b in res["pairs"]["bins"])
        res["passed"] = ok
        res["render_cross_check_passed"] = all(b["pass"] for b in res["render"]["bins"])
        failed += not ok
        (args.merged_dir / scene / "f0_check.json").write_text(json.dumps(res, indent=1))
        note = "" if res["render_cross_check_passed"] else " (rendered cross-check miss recorded)"
        print(f"{'PASS' if ok else 'FAIL'}{note} {scene}: pairs {res['pairs']['n_pairs']:,} of ours "
              f"{res['pairs']['n_ours_subset']:,} / F0 {res['pairs']['n_f0']:,}; F0 pixel offset p99 "
              f"{np.round(res['pairs']['f0_offset_px_p99'], 4).tolist()}")
        for name in ("pairs", "render"):
            for b in res[name]["bins"]:
                print(f"  {name:6s} {b['bin_m'][0]:4.0f}-{b['bin_m'][1]:<4.0f} m  n {b['n']:>10,}  median "
                      f"{b['median']:.4f}  IQR [{b['iqr'][0]:.4f}, {b['iqr'][1]:.4f}]  tol {b['tol']}  "
                      f"{'ok' if b['pass'] else 'FAIL'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
