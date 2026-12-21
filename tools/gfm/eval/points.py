"""B3 per-point predictions on the nuScenes LiDAR keyframes (G-05b plan Step 6, the **B1 interface** too).

Writes ``outputs/gfm/points/<arm>/<scene>/<sample_token>.npz``:
- ``pred`` (P,) uint8: nuScenes-lidarseg 16-class index of each in-scope point; 254 = covered but unknown, 255 = uncovered.
  The plan v1 E-sem readout (§7): density (opacity x kernel) of the known Gaussians within 0.3 m, no fallback;
- ``pred_r010``, ``pred_r020``: the same readout at 0.1 m and 0.2 m;
- ``pred_fallback``: 0.3 m plus the nearest known Gaussian within 1 m (the readout of the approved plan; secondary);
- ``scope_idx`` (P,) int32: indices of those points in the sample's LIDAR_TOP point array (file order);
- ``cache_hash`` (str), ``frames`` (6, 3) str: the keyframe's (scene, cam, t_us);
- ``n_lidar`` (int): points in the sweep.
A B1 writer produces the same file with the same ``scope_idx`` (``nusc_io.frustum_scope``) and the same cache hash.

Scope: LIDAR_TOP points inside >= 1 of the keyframe's six camera frustums (native image, our native c2w and K) and at
most 50 m from the LiDAR (3D). The devkit transform lidar -> ego(lidar time) -> global, then ``- world_origin``.

Gaussians (``vote.py`` does the vote): all merged static Gaussians; the dynamic Gaussians of the window that reads out
keyframe k (``merged['readout_window'][k]``) at the timestamp of the earliest-firing keyframe camera whose frustum
contains the point (points in no frustum are out of scope, so the LiDAR-time fallback never applies).

    python tools/gfm/eval/points.py --scenes scene-0002 [--hist own|all] [--tau-w 1] [--hist-file b3.npz]

The arm directory is ``<hist-file stem>-<hist>-tau<tau_w>`` (``b3-own-tau1``) unless ``--arm`` is given.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.gfm import cameras as C
from tools.gfm.common import REPO, read_scenes
from tools.gfm.eval import nusc_io as N
from tools.gfm.eval import vote as V


N_LIST = 28
READOUTS = {"pred": (0.3, None), "pred_r010": (0.1, None), "pred_r020": (0.2, None), "pred_fallback": (0.3, 1.0)}

def dynamic_layer(merged, wi: int):
    """Window ``wi``'s dynamic layer (CPU) and the row mask of the merged dynamic arrays, or (None, None)."""
    import torch

    from instant_nurec.primitives.kelvin_primitive import KelvinDynamicLayer

    if "dyn_window_id" not in merged:
        return None, None
    m = np.nonzero(merged["dyn_window_id"] == wi)[0]
    if not len(m):
        return None, None
    t = lambda k: torch.as_tensor(merged[k][m])
    layer = KelvinDynamicLayer(rotations=t("dyn_rotations").float(), scales=t("dyn_scales").float(),
                               rgb=t("dyn_rgb").float(), max_densities=t("dyn_max_densities").float(),
                               keyframe_positions=t("dyn_keyframe_positions").float(),
                               keyframe_timestamps_us=t("dyn_keyframe_timestamps_us").long(),
                               falloff=bool(merged["dyn_falloff"]))
    return layer, m


def dynamic_at(layer, t_us: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """positions, unit quats wxyz, linear scales, opacities of a dynamic layer at ``t_us`` (numpy, float64)."""
    import torch

    cur = layer.interpolate(int(t_us))
    quats = torch.nn.functional.normalize(cur.rotations.float(), dim=-1)
    return tuple(np.asarray(x.detach().cpu(), np.float64) for x in (
        cur.positions, quats, cur.scales, cur.densities[:, 0]))


def sample_cameras(index: dict, sample: dict) -> list[dict]:
    out = []
    for cam in N.CAMERAS:
        t = sample["cams"][cam][1]
        meta = index["cameras"][cam]
        out.append({"name": cam, "t_us": t, "c2w": C.native_c2w(index, cam, t), "K": np.asarray(meta["K"], np.float64),
                    "wh": tuple(int(v) for v in meta["wh"])})
    return out


class Backend:
    """The vote on the GPU (``device`` cuda / cpu, ``vote_gpu.py``) or the numpy / KD-tree reference
    (``device="numpy"``, ``vote.py``): same rule, same output."""

    def __init__(self, device: str, n_classes: int, M: np.ndarray, tau_w: float):
        self.device, self.n_classes, self.M, self.tau_w = device, n_classes, M, tau_w
        self.numpy = device == "numpy"
        if not self.numpy:
            import torch

            self.torch = torch
            self.dev = torch.device(device)
            self.Mt = torch.as_tensor(M, device=self.dev)

    def static_source(self, merged, H_static: np.ndarray):
        if self.numpy:
            quats, scales = merged["static_quats"], merged["static_scales"]
            step = 1 << 21
            precision = np.concatenate([V.precision6(quats[a:a + step], scales[a:a + step])
                                        for a in range(0, len(quats), step)])
            p_eval, known = V.precompute_eval_labels(H_static, self.n_classes, self.M, self.tau_w)
            return V.Source(positions=merged["static_positions"], quats=quats, scales=scales,
                            opacities=merged["static_opacities"], labels=V.gather_labels(p_eval, known),
                            precision=precision)
        from tools.gfm.eval import vote_gpu as G

        torch, dev, step = self.torch, self.dev, 1 << 21
        pos = torch.as_tensor(merged["static_positions"]).to(dev)
        opa = torch.as_tensor(merged["static_opacities"]).to(dev)
        quats, scales = merged["static_quats"], merged["static_scales"]
        P6, p_eval, known = [], [], []
        for a in range(0, len(pos), step):
            P6.append(G.precision6(torch.as_tensor(quats[a:a + step]).to(dev).float(),
                                   torch.as_tensor(scales[a:a + step]).to(dev).float()))
            p, kn = G.hist_to_eval(torch.as_tensor(H_static[a:a + step]).to(dev).float(), self.n_classes, self.Mt,
                                   self.tau_w)
            p_eval.append(p.half())
            known.append(kn)
        return G.Source(positions=pos, precision=torch.cat(P6), opacities=opa, p_eval=torch.cat(p_eval),
                        known=torch.cat(known))

    def dynamic_labels(self, H_win: np.ndarray, layer):
        """Per-window dynamic labels (and, on torch, its time-independent precision)."""
        if self.numpy:
            return H_win
        from tools.gfm.eval import vote_gpu as G

        torch = self.torch
        p, kn = G.hist_to_eval(torch.as_tensor(H_win).to(self.dev).float(), self.n_classes, self.Mt, self.tau_w)
        rot = torch.nn.functional.normalize(layer.rotations.float(), dim=-1).to(self.dev)
        return p, kn, G.precision6(rot, layer.scales.float().to(self.dev))

    def dynamic_source(self, layer, labels, t_us: int):
        pos, quat, scl, opa = dynamic_at(layer, t_us)
        if self.numpy:
            return V.Source(positions=pos, quats=quat, scales=scl, opacities=opa,
                            labels=lambda i, H=labels: V.hist_to_eval(H[i], self.n_classes, self.M, self.tau_w))
        from tools.gfm.eval import vote_gpu as G

        p, kn, P6 = labels
        t = lambda x: self.torch.as_tensor(x).to(self.dev).float()
        return G.Source(positions=t(pos), precision=P6, opacities=t(opa), p_eval=p, known=kn)

    def vote(self, pts: np.ndarray, sources: list, r_vote: float, r_fallback: float | None) -> np.ndarray:
        if self.numpy:
            return V.vote(pts, sources, self.M.shape[1], r_vote, r_fallback)
        from tools.gfm.eval import vote_gpu as G

        return G.vote(self.torch.as_tensor(pts).to(self.dev).float(), sources, self.M.shape[1], r_vote,
                      r_fallback).cpu().numpy()


def process_scene(scene: str, arm: str, hist: str, nusc, b3_path: Path, merged_path: Path, out_dir: Path,
                  tau_w: float = 1.0, every: int = 1, shard: tuple[int, int] = (0, 1), force: bool = False,
                  device: str = "cuda", log=print) -> dict:
    samples = N.scene_samples(nusc, scene)
    out = out_dir / arm / scene
    todo = [k for k, s in enumerate(samples) if not k % every and (k // every) % shard[1] == shard[0]
            and (force or not (out / f"{s['sample_token']}.npz").exists())]
    if not todo:
        log(f"{scene}: nothing to do for shard {shard[0]}/{shard[1]}")
        return {}
    b3 = np.load(b3_path)
    merged = np.load(merged_path)
    cache_hash = str(b3["cache_hash"])
    n_classes = int(b3["n_classes"])
    M, _ = N.class_matrix(N.CLASS_DIR / "map_nuscenes_lidarseg.yaml")
    index = C.load_index(scene)
    world_origin = np.asarray(merged["world_origin"], np.float64)
    readout_window = merged["readout_window"]
    if len(samples) != len(readout_window):
        raise ValueError(f"{scene}: {len(samples)} samples vs {len(readout_window)} read-out keyframes")
    t0 = time.time()
    be = Backend(device, n_classes, M, tau_w)
    static = be.static_source(merged, b3[f"hist_{hist}_static"])
    H_dyn = b3[f"hist_{hist}_dynamic"]
    log(f"{scene}: {len(merged['static_opacities']):,} static Gaussians: labels, precision and neighbour index in "
        f"{time.time() - t0:.0f} s")
    layers = {}
    out.mkdir(parents=True, exist_ok=True)
    stats = {"scene": scene, "arm": arm, "hist": hist, "cache_hash": cache_hash, "tau_w": tau_w,
             "hist_file": b3_path.name, "tau_w_in_file": float(b3["tau_w"]), "device": device, "samples": {}}
    for k, s in enumerate(samples):
        if k % every or (k // every) % shard[1] != shard[0]:
            continue
        path = out / f"{s['sample_token']}.npz"
        if path.exists() and not force:
            continue
        wi = int(readout_window[k])
        if wi not in layers:
            layer, rows = dynamic_layer(merged, wi)
            layers[wi] = (layer, None if rows is None else be.dynamic_labels(H_dyn[rows], layer))
        layer, dyn_labels = layers[wi]
        lid = N.load_lidar(nusc, s)
        pts = lid["xyz_global"] - world_origin
        scope_idx, t_pt = N.frustum_scope(pts, np.linalg.norm(lid["xyz"], axis=1), sample_cameras(index, s))
        preds = {k: np.full(len(scope_idx), V.UNCOVERED, np.uint8) for k in READOUTS}
        for t in np.unique(t_pt):
            sel = np.nonzero(t_pt == t)[0]
            sources = [static]
            if layer is not None:
                sources.append(be.dynamic_source(layer, dyn_labels, int(t)))
            for name, (r, r_fb) in READOUTS.items():
                preds[name][sel] = be.vote(pts[scope_idx[sel]], sources, r, r_fb)
        pred = preds["pred"]
        frames = np.array([[scene, c, str(s["cams"][c][1])] for c in N.CAMERAS])
        np.savez_compressed(path, **preds, scope_idx=scope_idx.astype(np.int32), cache_hash=cache_hash,
                            frames=frames, n_lidar=len(lid["xyz"]))
        stats["samples"][s["sample_token"]] = {
            "k": k, "n_scope": len(pred), "uncovered": float(np.mean(pred == V.UNCOVERED)),
            "unknown": float(np.mean(pred == V.UNKNOWN))}
        log(f"{scene} k={k} {s['sample_token'][:8]}: {len(pred):,} scope points, uncovered "
            f"{stats['samples'][s['sample_token']]['uncovered']:.3f}, unknown "
            f"{stats['samples'][s['sample_token']]['unknown']:.3f}, {time.time() - t0:.0f} s", flush=True)
    (out / f"points_stats_{shard[0]}of{shard[1]}.json").write_text(json.dumps(stats, indent=1))
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", required=True)
    N.add_hist_args(ap)
    ap.add_argument("--b3-dir", type=Path, default=REPO / "outputs/gfm/b3")
    ap.add_argument("--merged-dir", type=Path, default=REPO / "outputs/gfm/merged")
    ap.add_argument("--out-dir", type=Path, default=REPO / "outputs/gfm/points")
    ap.add_argument("--every", type=int, default=1, help="process every n-th keyframe (smoke tests)")
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th selected keyframe, offset i "
                    "(several processes on one scene each build the KD-tree; the files do not collide)")
    ap.add_argument("--workers", type=int, default=1, help="KD-tree query threads (--device numpy)")
    ap.add_argument("--device", default="cuda", help="cuda | cpu (torch hash-grid vote) | numpy (KD-tree reference)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    nusc = N.load_nusc()
    shard = tuple(int(x) for x in args.shard.split("/"))
    V.WORKERS = args.workers
    arm = args.arm or N.arm_name(args.hist_file, args.hist, args.tau_w)
    for scene in read_scenes(args.scenes):
        process_scene(scene, arm, args.hist, nusc, args.b3_dir / scene / args.hist_file,
                      args.merged_dir / scene / "merged.npz", args.out_dir, args.tau_w, args.every, shard, args.force, args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
