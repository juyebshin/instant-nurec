"""E-sem (G-05b plan Step 6): pooled-confusion mIoU over the 16 lidarseg classes from per-point files.

Reads ``outputs/gfm/points/<arm>/<scene>/<sample_token>.npz`` (``points.py``; B1 writes the same), the lidarseg ground
truth (16 eval classes, ``GT_IGNORE`` dropped) and each point's range from the LiDAR, and writes per scene
``outputs/gfm/eval/<arm>/e_sem/<scene>.json`` in the format ``verdict.load_arm`` reads from a directory:
``{"arm", "scene", "cache_hash", "frames", "confusion" (16 x 18), "range_bins": {"0-10": confusion, ...},
"readouts": {"pred_r010": confusion, ...}, ...}``. ``confusion`` is the main readout ``pred`` (``points.py``: 0.3 m, no
fallback); ``readouts`` holds the secondary ones present in the files (0.1 m, 0.2 m, 0.3 m + 1 m fallback).
plus ``outputs/gfm/eval/<arm>/e_sem_summary.json``: pooled (all scenes) primary mIoU (254 / 255 = misses), covered-only
mIoU, coverage, per-class IoU, range bins, and the failing-scene stratum (scene-0925, -0183, -0315, -0927) against the
rest. All values in mIoU percentage points.

    python tools/gfm/eval/e_sem.py [--hist own|all] [--tau-w 1] [--hist-file b3.npz | --arm b1] [--scenes tools/gfm/scenes/eval10.txt]
"""

from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.gfm.common import REPO, read_scenes
from tools.gfm.eval import metrics
from tools.gfm.eval import nusc_io as N
from tools.gfm.eval.verdict import FAILING_STRATUM


def score_scene(scene: str, arm: str, points_dir: Path, nusc, lut: np.ndarray) -> dict:
    files = sorted((points_dir / arm / scene).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"{scene}: no per-point files under {points_dir / arm / scene}")
    conf = np.zeros((metrics.N_CLASSES, metrics.N_PRED_COLS), np.int64)
    bins = {metrics.range_bin_label(lo, hi): conf * 0 for lo, hi in metrics.RANGE_BINS_M}
    extra = {k: conf * 0 for k in np.load(files[0]).files if k.startswith("pred_")}
    hashes, frames, n_points = set(), [], 0
    for f in files:
        d = np.load(f)
        hashes.add(str(d["cache_hash"]))
        frames += d["frames"].tolist()
        lid = _lidar_gt(nusc, f.stem, lut)
        idx = d["scope_idx"]
        pred, gt, rng = d["pred"], lid["gt"][idx], np.linalg.norm(lid["xyz"][idx], axis=1)
        conf += metrics.confusion(pred, gt)
        for k in extra:
            extra[k] += metrics.confusion(d[k], gt)
        for k, c in metrics.range_bin_confusions(pred, gt, rng).items():
            bins[k] += c
        n_points += len(idx)
    if len(hashes) != 1:
        raise ValueError(f"{scene}: several cache hashes {sorted(hashes)}")
    return {"arm": arm, "scene": scene, "cache_hash": hashes.pop(), "frames": frames, "confusion": conf.tolist(),
            "range_bins": {k: v.tolist() for k, v in bins.items()}, "readouts": {k: v.tolist() for k, v in extra.items()},
            "n_samples": len(files), "n_scope_points": n_points}


def _lidar_gt(nusc, sample_token: str, lut: np.ndarray) -> dict:
    sample = nusc.get("sample", sample_token)
    sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    T = np.eye(4)  # global pose is not needed for GT / range
    return N.load_lidar(nusc, {"lidar_token": sd["token"], "lidar_path": sd["filename"], "sample_token": sample_token,
                               "T_lidar_global": T}, lut)


def summarize_arm(records: list[dict]) -> dict:
    def pooled(recs):
        conf = np.sum([np.asarray(r["confusion"]) for r in recs], 0) if recs else None
        if conf is None:
            return None
        bins = {k: metrics.summarize(np.sum([np.asarray(r["range_bins"][k]) for r in recs], 0))
                for k in recs[0]["range_bins"]}
        readouts = {k: metrics.summarize(np.sum([np.asarray(r["readouts"][k]) for r in recs], 0))
                    for k in recs[0].get("readouts", {})}
        return {**metrics.summarize(conf), "range_bins": bins, "readouts": readouts, "scenes": [r["scene"] for r in recs]}

    failing = [r for r in records if r["scene"] in FAILING_STRATUM]
    rest = [r for r in records if r["scene"] not in FAILING_STRATUM]
    return {"unit": "percentage points", "n_scenes": len(records), "all": pooled(records),
            "failing_stratum": pooled(failing), "remaining": pooled(rest),
            "per_scene_miou": {r["scene"]: metrics.miou(np.asarray(r["confusion"])) for r in records}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    N.add_hist_args(ap)
    ap.add_argument("--scenes", default=None, help="scene list (default: every scene with per-point files)")
    ap.add_argument("--points-dir", type=Path, default=REPO / "outputs/gfm/points")
    ap.add_argument("--out-dir", type=Path, default=REPO / "outputs/gfm/eval")
    args = ap.parse_args()
    arm = args.arm or N.arm_name(args.hist_file, args.hist, args.tau_w)
    scenes = read_scenes(args.scenes) if args.scenes else sorted(p.name for p in (args.points_dir / arm).iterdir()
                                                                if p.is_dir())
    nusc = N.load_nusc()
    lut = N.lidarseg_lut(nusc)
    out = args.out_dir / arm / "e_sem"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for scene in scenes:
        rec = score_scene(scene, arm, args.points_dir, nusc, lut)
        (out / f"{scene}.json").write_text(json.dumps(rec))
        records.append(rec)
        c = np.asarray(rec["confusion"])
        print(f"{scene}: mIoU {metrics.miou(c):.2f}, covered-only {metrics.miou(c, True):.2f}, coverage "
              f"{metrics.coverage(c):.1f} % ({rec['n_scope_points']:,} points)", flush=True)
    summary = summarize_arm(records)
    (args.out_dir / arm / "e_sem_summary.json").write_text(json.dumps(summary, indent=1))
    a = summary["all"]
    print(f"{arm} pooled over {len(records)} scenes: mIoU {a['miou']:.2f}, covered-only {a['miou_covered_only']:.2f}, "
          f"coverage {a['coverage']:.1f} %")
    return 0


if __name__ == "__main__":
    sys.exit(main())
