"""G-05b result files with provenance (plan AC 8 and Step 8), pooled from the scorers' per-scene JSONs.

``b3`` writes ``results/gfm/G-05b/b3b_eval10.json`` for one arm (default ``b3-own-tau1``) on eval-10. The arm is B3b
of plan v1 §8 (B0 Gaussians, contribution-weighted lifting) with the SAM3 teacher (class list v1 prompts):
- E-sem primary (pooled mIoU, unknown / uncovered = misses) of the plan v1 readout (density within 0.3 m, no fallback)
  and secondary (covered-only, coverage, per class, range bins, the failing-scene stratum vs the rest, and the readouts
  at 0.1 m, 0.2 m and 0.3 m + 1 m fallback);
- E-occ, E-con, and frame sanity per scene;
- LiDAR's role (plan v1 §1 and §4.6);
- provenance: checkpoint path, sha256 and step, git state plus the sha256 of every ``tools/gfm`` file (untracked, so
  not in the git diff), SAM3 weights, prompts and cache hash, class list, tau_w, split, scene list and the
  (scene, cam, t_us) list.

``ablations`` writes ``results/gfm/G-05b/ablations_eval10.json``:
- E-sem of B-all vs B-own and of A4 vs A1 (``a4-own-tau1`` vs ``b3-own-tau1``) on eval-10, each with the paired
  scene bootstrap of D = mIoU(first) - mIoU(second) (``verdict.paired_bootstrap``; the delta outcome there is not a
  verdict);
- tau_w in {0.25, 1, 4} on the dev scenes.

Both files are labelled preliminary, single run, training-free.

    python tools/gfm/eval/report.py b3 [--arm b3-own-tau1]
    python tools/gfm/eval/report.py ablations
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.gfm.common import B0_STEP, REPO, SAM3_CACHE, git_state, read_scenes, sha256_file
from tools.gfm.eval import e_occ, e_sem, metrics, verdict


EVAL = REPO / "outputs/gfm/eval"
OUT = REPO / "results/gfm/G-05b"
SCENES = REPO / "tools/gfm/scenes"
SAM3_META = SAM3_CACHE / "meta.json"
STATUS = "preliminary; single run; training-free (B0 and SAM3 weights unchanged; labels lifted, nothing trained)"
LIDAR_ROLE = {
    "training_supervision": "yes: B0 (geo fine-tune) trained on LiDAR-aligned MoGe-3 depth labels",
    "feed_forward_input_at_inference": "no: B0 takes images and poses only",
    "post_hoc_correction_or_fusion": "no: B3b lifts camera labels onto B0's Gaussians without LiDAR",
    "evaluation": "LIDAR_TOP keyframe points are the E-sem query points (lidarseg labels) and Occ3D's source",
}


def per_scene(arm: str, metric: str, scenes: list[str]) -> list[dict]:
    d = EVAL / arm / metric
    missing = [s for s in scenes if not (d / f"{s}.json").exists()]
    if missing:
        raise FileNotFoundError(f"{arm} {metric}: no result for {missing}")
    return [json.loads((d / f"{s}.json").read_text()) for s in scenes]


def pooled_sem(arm: str, scenes: list[str]) -> dict:
    return e_sem.summarize_arm(per_scene(arm, "e_sem", scenes))


def pooled_occ(arm: str, scenes: list[str]) -> dict:
    recs = per_scene(arm, "e_occ", scenes)
    conf = np.sum([r["confusion"] for r in recs], 0)
    geo = {k: sum(r["geometry"][k] for r in recs) for k in ("tp", "fp", "fn")}
    return {"unit": "percentage points", "scenes": scenes, **e_occ.summarize(conf, geo)}


def pooled_con(arm: str, scenes: list[str]) -> dict:
    from tools.gfm.eval import e_con  # imports gsplat: only when E-con is reported

    acc = e_con.new_acc()
    for r in per_scene(arm, "e_con", scenes):
        for k in acc:
            acc[k] = acc[k] + (np.asarray(r["confusions"][k]) if k in r["confusions"] else r[k])
    return {**e_con.summarize(acc), "scenes": scenes}


def frames_of(arm: str, scenes: list[str]) -> list:
    return sorted({tuple(f) for r in per_scene(arm, "e_sem", scenes) for f in r["frames"]})


def provenance(scenes: list[str], arm: str) -> dict:
    manifest = json.loads((REPO / "outputs/gfm/b0_export/manifest.json").read_text())
    sam3 = json.loads(SAM3_META.read_text())
    code = sorted(p for p in (REPO / "tools/gfm").rglob("*") if p.suffix in (".py", ".yaml", ".txt") and
                  "__pycache__" not in p.parts)
    b3 = np.load(REPO / "outputs/gfm/b3" / scenes[0] / "b3.npz")
    return {
        "checkpoint": {"path": manifest["checkpoint"], "sha256": manifest["checkpoint_sha256"], "step": B0_STEP},
        "export": {"window_rule": manifest["window_rule"], "n_frames": manifest["n_frames"],
                   "run_ids": {s: manifest["logs"][s]["run_id"] for s in scenes if s in manifest["logs"]}},
        "git": git_state(),
        "code_sha256": {str(p.relative_to(REPO)): sha256_file(p) for p in code},
        "sam3": {"weights": sam3["weights"], "cache_root": str(SAM3_META.parent), "cache_hash": sam3["cache_hash"],
                 "prompts": sam3["prompts"],
                 "score_threshold": sam3["score_threshold"], "licence_file": sam3["licence"]["path"],
                 "licence_note": "terms not restated; flagged for the user (tools/gfm/README.md)"},
        "class_list": {"version": str(b3["class_list_version"]), "n_classes": int(b3["n_classes"]),
                       "sha256": sam3["class_list_sha256"]},
        "config": {"arm": arm, "lifting": "A1 gradient back-projection, gsplat 3DGUT (training renderer settings)",
                   "resolution": str(b3["resolution"]), "tau_w_native_px_area": float(b3["tau_w"]),
                   "e_sem_readout": "known Gaussians' opacity x kernel within 0.3 m, no fallback (plan v1 §7); "
                   "secondary 0.1 m, 0.2 m, 0.3 m + nearest known within 1 m; LiDAR scope <= 50 m in >= 1 camera "
                   "frustum"},
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "argv": sys.argv,
    }


def report_b3(arm: str) -> dict:
    scenes = read_scenes(str(SCENES / "eval10.txt"))
    sem = pooled_sem(arm, scenes)
    sanity = {s: json.loads((EVAL / "checks" / f"frame_sanity_{s}.json").read_text()) for s in scenes}
    return {
        "slice": "G-05b", "arm": "B3b", "status": STATUS, "lidar_role": LIDAR_ROLE,
        "baseline": "B3b (plan v1 §8): B0 feed-forward Gaussians, contribution-weighted lifting of SAM3 labels "
                    f"(class list {json.loads(SAM3_META.read_text())['class_list_version']} prompts)",
        "split": {"name": "eval-10 (nuScenes geo-val): 4 F0-failing scenes + 6 stratified", "scenes": scenes,
                  "frames": frames_of(arm, scenes)},
        "e_sem": {"primary": {k: sem["all"][k] for k in ("miou",)}, "secondary": sem},
        "e_occ": pooled_occ(arm, scenes),
        "e_con": pooled_con(arm, scenes),
        "frame_sanity": {s: {"median_m_0_10": v["bands"]["0-10"]["median_m"], "pass": v["pass"]}
                         for s, v in sanity.items()},
        "provenance": provenance(scenes, arm),
    }


def compare(a: str, b: str, scenes: list[str]) -> dict:
    ra, rb = per_scene(a, "e_sem", scenes), per_scene(b, "e_sem", scenes)
    if [r["frames"] for r in ra] != [r["frames"] for r in rb]:
        raise ValueError(f"{a} and {b} score different frames")
    ca = np.stack([np.asarray(r["confusion"]) for r in ra])
    cb = np.stack([np.asarray(r["confusion"]) for r in rb])
    boot = verdict.paired_bootstrap(ca, cb, delta=0.0, n_resamples=10_000, seed=0)
    return {"a": a, "b": b, "scenes": scenes, "d_point": boot["d_point"], "ci95": boot["ci95"],
            "e_sem_a": e_sem.summarize_arm(ra), "e_sem_b": e_sem.summarize_arm(rb),
            "per_scene_d": {s: metrics.miou(x) - metrics.miou(y) for s, x, y in zip(scenes, ca, cb)}}


def report_ablations() -> dict:
    ev = read_scenes(str(SCENES / "eval10.txt"))
    dev = read_scenes(str(SCENES / "dev.txt"))
    a4 = {s: json.loads((REPO / "outputs/gfm/b3" / s / "a4.json").read_text()) for s in ev}
    return {
        "slice": "G-05b", "status": STATUS, "lidar_role": LIDAR_ROLE,
        "unit": "mIoU percentage points; D = first arm - second arm",
        "b_all_vs_b_own": compare("b3-all-tau1", "b3-own-tau1", ev),
        "a4_vs_a1": {**compare("a4-own-tau1", "b3-own-tau1", ev),
                     "a4_label_counts": a4,
                     "note": "A4 = SAM3 label of each static Gaussian's own source pixel; dynamic Gaussians as A1"},
        "tau_w_dev": {t: pooled_sem(f"b3-own-tau{t}", dev) for t in ("0.25", "1", "4")},
        "provenance": provenance(ev, "ablations"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("b3", "ablations"))
    ap.add_argument("--arm", default="b3-own-tau1")
    args = ap.parse_args()
    res = report_b3(args.arm) if args.what == "b3" else report_ablations()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("b3b_eval10.json" if args.what == "b3" else "ablations_eval10.json")
    path.write_text(json.dumps(res, indent=1))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
