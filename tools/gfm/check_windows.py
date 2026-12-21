"""Check the B0 export's windows against F0's rule (G-05b plan Step 0c, AC 2).

For every scene: one chunk per window of ``windows(K, 8)`` over the reference camera's keyframes, chunk i's reference
camera frames = that window's keyframes (by t_us), every camera's frames are keyframes of the index, 8 distinct frames
per camera, and the windows' read-out sets cover every keyframe exactly once.

    python tools/gfm/check_windows.py --scenes tools/gfm/scenes/eval10.txt [--export-dir outputs/gfm/b0_export]
"""

from __future__ import annotations

import argparse
import pickle
import sys

from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.gfm import blocks
from tools.gfm.common import REPO, chunk_plys, index_path, read_scenes


def check_scene(scene: str, export_dir: Path, n: int = 8) -> list[str]:
    with open(index_path(scene), "rb") as f:
        index = pickle.load(f)
    cams = list(index["cameras"])
    kf_t = {c: {int(index["frames"][c][i]["t_us"]) for i in blocks.keyframe_indices(index, c)} for c in cams}
    ref_t = sorted(kf_t[cams[0]])
    wins = blocks.windows(len(ref_t), n)
    plys = chunk_plys(export_dir, scene)
    errors = []
    if len(plys) != len(wins):
        errors.append(f"{len(plys)} chunks, expected {len(wins)} windows (K = {len(ref_t)})")
    readout = []
    for i, (ply, (start, ro)) in enumerate(zip(plys, wins)):
        cam = np.load(ply.with_suffix(".cameras.npz"))
        names, t = cam["camera"].astype(str), cam["timestamps_us"].astype(np.int64)
        got_ref = sorted(int(x) for x in t[names == cams[0]])
        if got_ref != ref_t[start:start + n]:
            errors.append(f"chunk {i}: {cams[0]} frames {got_ref} != window {ref_t[start:start + n]}")
        for c in cams:
            tc = [int(x) for x in t[names == c]]
            if len(tc) != n or len(set(tc)) != n:
                errors.append(f"chunk {i}: {c} has {len(tc)} frames ({len(set(tc))} distinct), expected {n}")
            if not set(tc) <= kf_t[c]:
                errors.append(f"chunk {i}: {c} frames {sorted(set(tc) - kf_t[c])} are not keyframes")
        readout += ro
    if sorted(readout) != list(range(len(ref_t))):
        errors.append("read-out does not cover every keyframe exactly once")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", required=True)
    parser.add_argument("--export-dir", type=Path, default=REPO / "outputs/gfm/b0_export")
    args = parser.parse_args()
    failed = 0
    for scene in read_scenes(args.scenes):
        try:
            errors = check_scene(scene, args.export_dir)
        except FileNotFoundError as e:
            errors = [str(e)]
        failed += bool(errors)
        print(f"{'FAIL' if errors else 'PASS'} {scene}" + "".join(f"\n  {e}" for e in errors))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
