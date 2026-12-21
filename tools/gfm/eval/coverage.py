"""Why the E-sem density readout leaves LiDAR points unlabelled (G-05b diagnostic; no metric, no gate).

Each in-scope LiDAR point (``points.py`` scope) of every ``--every``-th keyframe and of the middle keyframe gets the
first cause that applies, against the static Gaussians and the read-out window's dynamic Gaussians at the point's
camera time (as ``points.py``):

  0 labelled       a known Gaussian within 0.3 m with a scored class has opacity x kernel > ``MIN_WEIGHT``
                   (= the ``pred`` readout labels the point; checked against the per-point file)
  1 ignored_class  known Gaussians reach the point, but every one carries only classes lidarseg-16 ignores (sky, ...)
  2 kernel_miss    a known Gaussian's centre is within 0.3 m, but its kernel is ~0 at the point
  3 label_unknown  only unknown Gaussians (labelled weight < tau_w) within 0.3 m
  4 gap            no Gaussian centre within 0.3 m; a known one within 1 m
  5 none           no known Gaussian centre within 1 m

For kernel misses, the known Gaussian with the smallest Mahalanobis distance is decomposed in its own axes: offset
along its thinnest axis (m) and that axis' scale (m), the Mahalanobis distance across (thin axis) and within its two
other axes, and the point's height minus the Gaussian's (m).

    python tools/gfm/eval/coverage.py --scenes tools/gfm/scenes/eval10.txt [--every 8] [--hist own] [--tau-w 1]

Writes ``outputs/gfm/eval/<arm>/coverage/<scene>.npz`` (``k<k>_{scope,cat,range,gt}`` per keyframe, kernel-miss
arrays ``miss_*``) and ``<scene>.json`` (counts by range bin and lidarseg class; agreement with ``pred``). Figures:
``vis.py --what coverage``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.gfm import cameras as C
from tools.gfm.common import REPO, read_scenes
from tools.gfm.eval import nusc_io as N
from tools.gfm.eval import vote as V
from tools.gfm.eval.points import dynamic_at, dynamic_layer, sample_cameras


CATS = ("labelled", "ignored_class", "kernel_miss", "label_unknown", "gap", "none")
RANGE_BINS = ((0, 10), (10, 20), (20, 30), (30, 50))
R_VOTE, R_GAP = 0.3, 1.0


def quad(d: np.ndarray, P6: np.ndarray) -> np.ndarray:
    """d^T Sigma^-1 d (squared Mahalanobis distance) from ``precision6`` rows, float64, >= 0."""
    P6 = np.asarray(P6, np.float64)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    return np.maximum(P6[:, 0] * x * x + P6[:, 1] * y * y + P6[:, 2] * z * z
                      + 2.0 * (P6[:, 3] * x * y + P6[:, 4] * x * z + P6[:, 5] * y * z), 0.0)


class Layer:
    """Gaussians with eval-space labels, a KD-tree over all centres and one over the known centres."""

    def __init__(self, pos, quats, scales, opa, H, n_classes, M, tau_w, precision=None):
        self.pos, self.quats, self.scales, self.opa = pos, quats, scales, opa
        self.p_eval, self.known = V.precompute_eval_labels(H, n_classes, M, tau_w)
        self.precision = precision if precision is not None else V.precision6(quats, scales)
        self.tree = cKDTree(np.asarray(pos, np.float64), balanced_tree=False, compact_nodes=False)
        kn = np.nonzero(self.known)[0]
        self.known_tree = cKDTree(np.asarray(pos[kn], np.float64), balanced_tree=False, compact_nodes=False)


def classify(P: np.ndarray, layers: list[Layer]) -> tuple[np.ndarray, dict]:
    """Cause per point (``CATS`` index) and the kernel-miss decomposition (rows of the kernel-miss points)."""
    n = len(P)
    lab, ign, kn_near, near = (np.zeros(n, bool) for _ in range(4))
    best = np.full(n, np.inf)
    best_ref = np.full((n, 2), -1, np.int64)  # (layer, Gaussian) of the closest known Gaussian in Mahalanobis terms
    d_known = np.full(n, np.inf)
    for li, L in enumerate(layers):
        pt, g = V.neighbours(L.tree, P, R_VOTE)
        if len(pt):
            near[pt] = True
            m2 = quad(P[pt] - L.pos[g], L.precision[g])
            strong = L.opa[g] * np.exp(-0.5 * m2) > V.MIN_WEIGHT
            known = L.known[g]
            valid = L.p_eval[g].sum(1) > 0
            lab[pt[known & strong & valid]] = True
            ign[pt[known & strong & ~valid]] = True
            kn_near[pt[known]] = True
            k = np.nonzero(known)[0]
            if len(k):
                o = k[np.lexsort((m2[k], pt[k]))]
                first = o[np.flatnonzero(np.diff(pt[o], prepend=-1))]
                better = m2[first] < best[pt[first]]
                best[pt[first[better]]] = m2[first[better]]
                best_ref[pt[first[better]]] = np.stack([np.full(better.sum(), li), g[first[better]]], 1)
        if len(L.known_tree.data):
            dist, _ = L.known_tree.query(P, distance_upper_bound=R_GAP, workers=V.WORKERS)
            d_known = np.minimum(d_known, dist)
    cat = np.full(n, 5, np.uint8)
    cat[~near & (d_known <= R_GAP)] = 4
    cat[near & ~kn_near] = 3
    cat[kn_near] = 2
    cat[ign & ~lab] = 1
    cat[lab] = 0
    miss = np.nonzero(cat == 2)[0]
    dec = {k: np.zeros(len(miss), np.float32) for k in ("off_thin", "s_thin", "m_thin", "m_inplane", "dz")}
    for li, L in enumerate(layers):
        r = miss[best_ref[miss, 0] == li]
        if not len(r):
            continue
        g = best_ref[r, 1]
        d = P[r] - L.pos[g]
        local = np.einsum("nji,nj->ni", V.quat_to_rotmat(np.asarray(L.quats[g], np.float64)), d)
        s = np.asarray(L.scales[g], np.float64)
        thin = s.argmin(1)
        rows = np.arange(len(r))
        m = np.abs(local) / s
        at = np.searchsorted(miss, r)
        dec["off_thin"][at] = np.abs(local[rows, thin])
        dec["s_thin"][at] = s[rows, thin]
        dec["m_thin"][at] = m[rows, thin]
        m[rows, thin] = 0
        dec["m_inplane"][at] = np.sqrt((m ** 2).sum(1))
        dec["dz"][at] = d[:, 2]
    return cat, dec


def process_scene(scene: str, arm: str, hist_file: str, hist: str, tau_w: float, every: int, nusc, lut,
                  out_dir: Path) -> dict:
    samples = N.scene_samples(nusc, scene)
    ks = sorted({k for k in range(len(samples)) if k % every == 0} | {len(samples) // 2})
    b3 = np.load(REPO / "outputs/gfm/b3" / scene / hist_file)
    merged = np.load(REPO / "outputs/gfm/merged" / scene / "merged.npz")
    n_classes = int(b3["n_classes"])
    M, _ = N.class_matrix(N.CLASS_DIR / "map_nuscenes_lidarseg.yaml")
    t0 = time.time()
    quats, scales = merged["static_quats"], merged["static_scales"]
    step = 1 << 21
    prec = np.concatenate([V.precision6(quats[a:a + step], scales[a:a + step]) for a in range(0, len(quats), step)])
    static = Layer(merged["static_positions"], quats, scales, merged["static_opacities"], b3[f"hist_{hist}_static"],
                   n_classes, M, tau_w, prec)
    print(f"{scene}: static layer ready in {time.time() - t0:.0f} s", flush=True)
    H_dyn = b3[f"hist_{hist}_dynamic"]
    index = C.load_index(scene)
    origin = np.asarray(merged["world_origin"], np.float64)
    out, misses = {}, {k: [] for k in ("k", "off_thin", "s_thin", "m_thin", "m_inplane", "dz", "range", "gt")}
    counts_range = np.zeros((len(RANGE_BINS), len(CATS)), np.int64)
    counts_gt = np.zeros((16, len(CATS)), np.int64)
    agree = [0, 0]
    pts_dir = REPO / "outputs/gfm/points" / arm / scene
    windows = {}
    for k in ks:
        s = samples[k]
        lid = N.load_lidar(nusc, s, lut)
        pts = lid["xyz_global"] - origin
        rng = np.linalg.norm(lid["xyz"], axis=1)
        scope, t_pt = N.frustum_scope(pts, rng, sample_cameras(index, s))
        wi = int(merged["readout_window"][k])
        if wi not in windows:
            windows[wi] = dynamic_layer(merged, wi)
        layer, rows = windows[wi]
        cat = np.zeros(len(scope), np.uint8)
        dec = {key: np.zeros(len(scope), np.float32) for key in ("off_thin", "s_thin", "m_thin", "m_inplane", "dz")}
        for t in np.unique(t_pt):
            sel = np.nonzero(t_pt == t)[0]
            layers = [static]
            if layer is not None:
                pos, q, sc, op = dynamic_at(layer, int(t))
                layers.append(Layer(pos, q, sc, op, H_dyn[rows], n_classes, M, tau_w))
            c, d = classify(pts[scope[sel]], layers)
            cat[sel] = c
            for key, v in d.items():
                dec[key][sel[c == 2]] = v
        f = np.load(pts_dir / f"{s['sample_token']}.npz")
        if not np.array_equal(f["scope_idx"], scope):
            raise ValueError(f"{scene} k={k}: scope differs from the per-point file")
        agree[0] += int(((f["pred"] < V.UNKNOWN) == (cat == 0)).sum())
        agree[1] += len(scope)
        r, gt = rng[scope], lid["gt"][scope]
        out.update({f"k{k}_scope": scope.astype(np.int32), f"k{k}_cat": cat, f"k{k}_range": r.astype(np.float32),
                    f"k{k}_gt": gt})
        for b, (lo, hi) in enumerate(RANGE_BINS):
            counts_range[b] += np.bincount(cat[(r >= lo) & (r < hi)], minlength=len(CATS))
        ok = gt < 16
        np.add.at(counts_gt, (gt[ok], cat[ok]), 1)
        m = cat == 2
        for key in ("off_thin", "s_thin", "m_thin", "m_inplane", "dz"):
            misses[key].append(dec[key][m])
        misses["k"].append(np.full(m.sum(), k, np.int16))
        misses["range"].append(r[m].astype(np.float32))
        misses["gt"].append(gt[m])
        print(f"{scene} k={k}: {len(scope):,} points, " + ", ".join(
            f"{c} {100 * np.mean(cat == i):.1f}%" for i, c in enumerate(CATS)) + f", {time.time() - t0:.0f} s",
            flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{scene}.npz", keyframes=np.array(ks), **out,
                        **{f"miss_{key}": np.concatenate(v) for key, v in misses.items()})
    rec = {"scene": scene, "arm": arm, "cats": CATS, "keyframes": ks, "range_bins": RANGE_BINS,
           "counts_by_range": counts_range.tolist(), "counts_by_gt_class": counts_gt.tolist(),
           "labelled_agrees_with_pred": agree[0] / agree[1], "cache_hash": str(b3["cache_hash"])}
    (out_dir / f"{scene}.json").write_text(json.dumps(rec, indent=1))
    print(f"{scene}: labelled vs pred agreement {agree[0] / agree[1]:.5f}", flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", required=True)
    N.add_hist_args(ap)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8, help="KD-tree query threads")
    args = ap.parse_args()
    V.WORKERS = args.workers
    arm = args.arm or N.arm_name(args.hist_file, args.hist, args.tau_w)
    nusc = N.load_nusc()
    lut = N.lidarseg_lut(nusc)
    for scene in read_scenes(args.scenes):
        process_scene(scene, arm, args.hist_file, args.hist, args.tau_w, args.every, nusc, lut,
                      REPO / "outputs/gfm/eval" / arm / "coverage")
    return 0


if __name__ == "__main__":
    sys.exit(main())
