"""A4 ablation arm: each static Gaussian takes the SAM3 label of its own source pixel (G-05b plan Step 8; option A4).

No renderer and no averaging: Step 1b recovered, for every merged static Gaussian, the context frame (keyframe t_us,
camera) and the 504 x 280 context pixel (row, col) whose ray it sits on (``merge_replay.py``: static_src_*). The
label is read from the SAM3 cache at the native pixel that contains that ray: native u = fx_n (col + 0.5 - cx_c) /
fx_c + cx_n (corner coordinates, the lifter's (j + 0.5) convention), pixel floor(u); same for v.

Output ``outputs/gfm/b3/<scene>/a4.npz`` with b3.npz's keys, so the scorers read it with ``--hist-file a4.npz``:
- hist_own_static (N, 32): one-hot of the source label x 1.0 (one native pixel of area), channel 31 = 1.0; a zero row
  (unknown) where the source is unconfirmed, the label is 255 (no SAM3 mask) or the pixel is ego.
- hist_own_dynamic: copied from b3.npz (dynamic Gaussians have no source attribution; A4 vs A1 compares static).

    python tools/gfm/a4.py --scenes tools/gfm/scenes/eval10.txt
"""

from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

import cv2
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.gfm import cameras as C
from tools.gfm.common import REPO, SAM3_CACHE, read_scenes
from tools.gfm.hist import ANY_CHANNEL, N_CHANNELS, NO_LABEL


def native_pixel(row: np.ndarray, col: np.ndarray, K_ctx: np.ndarray, K_nat: np.ndarray) -> tuple[np.ndarray, ...]:
    """Native (row, col) of the pixel containing the ray of context pixel (row, col)."""
    u = K_nat[0, 0] * (col + 0.5 - K_ctx[0, 2]) / K_ctx[0, 0] + K_nat[0, 2]
    v = K_nat[1, 1] * (row + 0.5 - K_ctx[1, 2]) / K_ctx[1, 1] + K_nat[1, 2]
    return np.floor(v).astype(np.int64), np.floor(u).astype(np.int64)


def source_labels(scene: str, merged: dict, cache: Path) -> tuple[np.ndarray, dict]:
    """uint8 label per merged static Gaussian (NO_LABEL where unknown) and counts of why labels are missing."""
    index = C.load_index(scene)
    n = len(merged["static_window_id"])
    out = np.full(n, NO_LABEL, np.uint8)
    t_us, cam = merged["static_src_t_us"].astype(np.int64), merged["static_src_cam"].astype(str)
    row, col = merged["static_src_row"].astype(np.int64), merged["static_src_col"].astype(np.int64)
    ok = merged["static_src_confirmed"].astype(bool)
    K_ctx = {str(c): k for c, k in zip(merged["w0_camera"], merged["w0_K"])}
    counts = {"n": n, "unconfirmed": int((~ok).sum()), "no_mask": 0, "ego": 0, "outside": 0}
    ego = {}
    for c in np.unique(cam[ok]):
        K_nat = np.asarray(index["cameras"][c]["K"], np.float64)
        w, h = (int(x) for x in index["cameras"][c]["wh"])
        ego[c] = C.native_ego_mask(index, c)
        for t in np.unique(t_us[ok & (cam == c)]):
            m = np.nonzero(ok & (cam == c) & (t_us == t))[0]
            sem = cv2.imread(str(cache / scene / c / str(int(t)) / "sem.png"), cv2.IMREAD_UNCHANGED)
            if sem is None:
                raise FileNotFoundError(f"no SAM3 label {scene} {c} {t}")
            r, q = native_pixel(row[m], col[m], K_ctx[c], K_nat)
            inside = (r >= 0) & (r < h) & (q >= 0) & (q < w)
            counts["outside"] += int((~inside).sum())
            m, r, q = m[inside], r[inside], q[inside]
            lab = sem[r, q]
            is_ego = ego[c][r, q]
            counts["ego"] += int(is_ego.sum())
            counts["no_mask"] += int(((lab == NO_LABEL) & ~is_ego).sum())
            out[m] = np.where(is_ego, NO_LABEL, lab)
    return out, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", required=True)
    parser.add_argument("--merged-dir", type=Path, default=REPO / "outputs/gfm/merged")
    parser.add_argument("--b3-dir", type=Path, default=REPO / "outputs/gfm/b3")
    parser.add_argument("--cache", type=Path, default=SAM3_CACHE)
    args = parser.parse_args()
    meta = json.loads((args.cache / "meta.json").read_text())
    for scene in read_scenes(args.scenes):
        merged = dict(np.load(args.merged_dir / scene / "merged.npz"))
        b3 = np.load(args.b3_dir / scene / "b3.npz")
        if str(b3["cache_hash"]) != meta["cache_hash"]:
            raise ValueError(f"{scene}: b3.npz cache hash differs from the cache's")
        lab, counts = source_labels(scene, merged, args.cache)
        H = np.zeros((len(lab), N_CHANNELS), np.float32)
        known = np.nonzero(lab != NO_LABEL)[0]
        H[known, lab[known]] = 1.0
        H[known, ANY_CHANNEL] = 1.0
        keep = ("class_list_version", "class_names", "n_classes", "cache_hash", "tau_w", "frames", "resolution")
        np.savez_compressed(args.b3_dir / scene / "a4.npz", hist_own_static=H, hist_own_dynamic=b3["hist_own_dynamic"],
                            labels="sam3-source-pixel", **{k: b3[k] for k in keep})
        counts["labelled_share"] = len(known) / max(len(lab), 1)
        (args.b3_dir / scene / "a4.json").write_text(json.dumps(counts, indent=1))
        print(f"{scene}: {counts}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
