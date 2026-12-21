# SPDX-License-Identifier: Apache-2.0
"""G-05b verdict: paired scene bootstrap of the E-sem primary metric, A (b3) against B (b1).

Unit: **percentage points** of pooled-confusion mIoU (0..100). ``--delta 1`` means 1 mIoU point (= 0.01 as a
fraction); fractions are never used here. Default delta = 1.0: plan v1 §10 target "E-sem within 1.0 mIoU of the strongest
B1 or better" (user decision 2026-12-04; was 2).

Arm input (what e_sem writes), either
* one JSON file: ``{"arm": str, "cache_hash": str, "frames": [[scene, cam, t_us], ...],
  "scenes": {scene: confusion}}``, or
* a directory of per-scene JSON files ``{"scene": str, "cache_hash": str, "frames": [...], "confusion": ...}``
  (all files of an arm must carry the same cache_hash and "arm" name, the name defaulting to the directory's;
  frames are concatenated).
``confusion`` is the ``(16, 18)`` integer matrix of ``metrics.confusion`` (rows GT class; columns pred class 0..15,
unknown, uncovered). Pooled confusion = sum over scenes.

Refusals (``VerdictError``, CLI exit 2): the two arms' sorted ``(scene, cam, t_us)`` lists differ, their
``cache_hash`` differ, their scene sets differ, or an arm's frames name a scene it has no confusion for.

Test: paired bootstrap over scenes, ``n_resamples`` draws with replacement from one rng (numpy ``default_rng(seed)``),
the same draw for both arms; per draw ``D = mIoU(A) - mIoU(B)`` on the pooled confusion of the drawn scenes;
95 % two-sided percentile interval ``[lo, hi]``. Outcome: ``matches_or_beats`` iff ``lo >= -delta``;
``clearly_loses`` iff ``hi < -delta``; else ``inconclusive``. Binding result: all scenes. Secondary: the named stratum
and its complement, each bootstrapped over its own scenes (fresh ``default_rng(seed)``).
"""

from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

import numpy as np


try:
    from tools.gfm.eval import metrics
except ImportError:  # run as a script: tools/gfm/eval is sys.path[0]
    import metrics  # type: ignore[no-redef]

FAILING_STRATUM = ("scene-0925", "scene-0183", "scene-0315", "scene-0927")
OUTCOMES = ("matches_or_beats", "inconclusive", "clearly_loses")


class VerdictError(ValueError):
    """The two arms are not comparable, or an arm file is malformed."""


class Arm:
    def __init__(self, name: str, cache_hash: str, frames: list, scenes: dict):
        self.name = name
        self.cache_hash = cache_hash
        self.frames = sorted((str(s), str(c), int(t)) for s, c, t in frames)
        self.scenes = {str(k): np.asarray(v, dtype=np.int64) for k, v in scenes.items()}
        for k, v in self.scenes.items():
            if v.shape != (metrics.N_CLASSES, metrics.N_PRED_COLS):
                raise VerdictError(f"arm {name}, scene {k}: confusion shape {v.shape}")
        stray = {s for s, _, _ in self.frames} - set(self.scenes)
        if stray:
            raise VerdictError(f"arm {name}: frames of scenes without a confusion: {sorted(stray)}")


def write_arm_file(path, arm: str, cache_hash: str, frames: list, scenes: dict) -> None:
    """Write the single-file arm format (``scenes``: scene -> confusion array)."""
    doc = {
        "arm": arm,
        "cache_hash": cache_hash,
        "frames": [list(f) for f in frames],
        "scenes": {k: np.asarray(v).tolist() for k, v in scenes.items()},
    }
    Path(path).write_text(json.dumps(doc))


def load_arm(path) -> Arm:
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.json"))
        if not files:
            raise VerdictError(f"no *.json in {path}")
        hashes, frames, scenes, names = set(), [], {}, set()
        for f in files:
            d = json.loads(f.read_text())
            hashes.add(d["cache_hash"])
            names.add(d.get("arm", path.name))
            frames += d["frames"]
            if d["scene"] in scenes:
                raise VerdictError(f"{path}: scene {d['scene']} appears twice")
            scenes[d["scene"]] = d["confusion"]
        if len(hashes) != 1:
            raise VerdictError(f"{path}: files carry several cache_hash values {sorted(hashes)}")
        if len(names) != 1:
            raise VerdictError(f"{path}: files carry several arm names {sorted(names)}")
        return Arm(names.pop(), hashes.pop(), frames, scenes)
    d = json.loads(path.read_text())
    return Arm(d.get("arm", path.stem), d["cache_hash"], d["frames"], d["scenes"])


def check_comparable(a: Arm, b: Arm) -> None:
    if a.cache_hash != b.cache_hash:
        raise VerdictError(f"cache_hash differs: {a.name}={a.cache_hash!r} vs {b.name}={b.cache_hash!r}")
    if a.frames != b.frames:
        sa, sb = set(a.frames), set(b.frames)
        raise VerdictError(
            f"(scene, cam, t_us) sets differ: {len(sa - sb)} only in {a.name}, {len(sb - sa)} only in {b.name}"
            f" (e.g. {sorted(sa ^ sb)[:3]}); duplicates {len(a.frames) - len(sa)}/{len(b.frames) - len(sb)}"
        )
    if set(a.scenes) != set(b.scenes):
        raise VerdictError(f"scene sets differ: {sorted(set(a.scenes) ^ set(b.scenes))}")


def classify(lo: float, hi: float, delta: float) -> str:
    if lo >= -delta:
        return "matches_or_beats"
    if hi < -delta:
        return "clearly_loses"
    return "inconclusive"


def paired_bootstrap(confs_a: np.ndarray, confs_b: np.ndarray, delta: float, n_resamples: int, seed: int) -> dict:
    """``confs_*``: ``(S, 16, 18)`` per-scene confusions, scene axis aligned between the arms."""
    n_scenes = confs_a.shape[0]
    if n_scenes == 0:
        raise VerdictError("no scenes to bootstrap")
    point = metrics.miou(confs_a.sum(0)) - metrics.miou(confs_b.sum(0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_scenes, size=(n_resamples, n_scenes))
    counts = np.zeros((n_resamples, n_scenes))  # (R, S): how often each scene is drawn
    np.add.at(counts, (np.arange(n_resamples)[:, None], idx), 1.0)
    pooled_a = (counts @ confs_a.reshape(n_scenes, -1).astype(np.float64)).reshape(n_resamples, *confs_a.shape[1:])
    pooled_b = (counts @ confs_b.reshape(n_scenes, -1).astype(np.float64)).reshape(n_resamples, *confs_b.shape[1:])
    d = metrics.miou(pooled_a) - metrics.miou(pooled_b)
    d = d[~np.isnan(d)]
    lo, hi = (float(x) for x in np.percentile(d, [2.5, 97.5]))
    return {
        "n_scenes": int(n_scenes),
        "d_point": float(point),
        "ci95": [lo, hi],
        "outcome": classify(lo, hi, delta),
        "a": metrics.summarize(confs_a.sum(0)),
        "b": metrics.summarize(confs_b.sum(0)),
        "n_resamples": int(n_resamples),
        "n_resamples_valid": int(d.size),
    }


def _stack(arm: Arm, scenes: list) -> np.ndarray:
    return np.stack([arm.scenes[s] for s in scenes])


def run_verdict(a: Arm, b: Arm, delta: float = 1.0, n_resamples: int = 10_000, seed: int = 0,
                stratum: tuple = FAILING_STRATUM) -> dict:
    check_comparable(a, b)
    scenes = sorted(a.scenes)
    in_stratum = [s for s in scenes if s in stratum]
    rest = [s for s in scenes if s not in stratum]

    def one(names: list, label: str) -> dict:
        if not names:
            return {"scenes": [], "note": f"no {label} scenes in these arms"}
        r = paired_bootstrap(_stack(a, names), _stack(b, names), delta, n_resamples, seed)
        r["scenes"] = names
        return r

    return {
        "arm_a": a.name,
        "arm_b": b.name,
        "unit": "mIoU percentage points",
        "delta": float(delta),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "cache_hash": a.cache_hash,
        "n_frames": len(a.frames),
        "scenes": scenes,
        "stratum_name": "failing",
        "stratum_scenes": list(stratum),
        "stratum_missing_from_arms": [s for s in stratum if s not in a.scenes],
        "binding": one(scenes, "all"),
        "strata": {"failing": one(in_stratum, "failing-stratum"), "remaining": one(rest, "remaining")},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", required=True, help="arm A (b3): arm JSON file or per-scene directory")
    ap.add_argument("--b", required=True, help="arm B (b1)")
    ap.add_argument("--delta", type=float, default=1.0, help="non-inferiority margin in mIoU points (1 = 0.01)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-resamples", type=int, default=10_000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        res = run_verdict(load_arm(args.a), load_arm(args.b), args.delta, args.n_resamples, args.seed)
    except VerdictError as e:
        print(f"verdict refused: {e}", file=sys.stderr)
        return 2
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    bd = res["binding"]
    print(f"D = {bd['d_point']:+.3f} pts, 95% CI [{bd['ci95'][0]:+.3f}, {bd['ci95'][1]:+.3f}], "
          f"delta = {res['delta']} -> {bd['outcome']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
