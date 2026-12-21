"""B0 per-window export (G-05b plan Step 0c): the geo fine-tune on exact keyframe windows, no merge.

Runs the unmodified ``instant_nurec`` predict path (``instant_nurec.cli.main`` with ``--index-path``) with
``KeyframeBlocksPMTIndexDataset`` swapped in for ``PMTIndexDataset`` for the duration of the call. Output per log:
``<log>_chunk{i}.{ply,dynamic.npz,cameras.npz,sky.npz}`` in one PLY world (dataset world - ``world_origin``), each
static set density-pruned at > 0.01 as the CLI does. ``--merge`` (which also KL-voxelises) and ``--render-video``
(whose chunk count assumes the default sampler) are not offered.

    python tools/gfm/export_b0.py --scenes tools/gfm/scenes/eval10.txt --output-dir outputs/gfm/b0_export

A ``manifest.json`` next to the exports records the checkpoint (path, sha256), the git state and each log's windows.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import pickle
import sys

from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from instant_nurec.datasets import pmt_index
from tools.gfm import blocks
from tools.gfm.common import B0_CHECKPOINT, REPO, chunk_plys, git_state, index_path, read_scenes, sha256_file


N_FRAMES = 8
MAX_CHUNKS = 12  # >= windows(K, 8) for K <= 96; the CLI drops the empty chunks past the last window


def expected_windows(path: Path, n: int = N_FRAMES) -> dict:
    """The reference camera's keyframe t_us per window and the read-out positions, as the subclass will chunk."""
    with open(path, "rb") as f:
        index = pickle.load(f)
    ref = next(iter(index["cameras"]))
    kf = blocks.keyframe_indices(index, ref)
    t = [int(index["frames"][ref][i]["t_us"]) for i in kf]
    return {"sequence_id": index["sequence_id"], "reference_camera": ref, "n_keyframes": len(kf),
            "windows": [{"start": s, "readout": r, "t_us": t[s:s + n]} for s, r in blocks.windows(len(kf), n)]}


@contextlib.contextmanager
def keyframe_blocks():
    """Swap ``PMTIndexDataset`` for the keyframe-window subclass where the predict datamodule imports it."""
    original = pmt_index.PMTIndexDataset
    pmt_index.PMTIndexDataset = blocks.KeyframeBlocksPMTIndexDataset
    try:
        yield
    finally:
        pmt_index.PMTIndexDataset = original


def exported(export_dir: Path, scene: str, expected: dict) -> bool:
    """Every window's PLY and its dynamic / cameras / sky sidecars exist (the newest run that has the scene)."""
    try:
        plys = chunk_plys(export_dir, scene)
    except FileNotFoundError:
        return False
    sidecars = (".dynamic.npz", ".cameras.npz", ".sky.npz")
    return len(plys) == len(expected["windows"]) and all(p.with_suffix(x).exists() for p in plys for x in sidecars)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", required=True, help="scene list file (one per line) or comma-separated names")
    parser.add_argument("--output-dir", type=Path, default=REPO / "outputs/gfm/b0_export")
    parser.add_argument("--checkpoint", type=Path, default=B0_CHECKPOINT)
    parser.add_argument("--skip-existing", action="store_true", help="skip logs already exported in full")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    scenes = read_scenes(args.scenes)
    paths = [index_path(s) for s in scenes]
    expected = {s: expected_windows(p) for s, p in zip(scenes, paths)}
    todo = [p for s, p in zip(scenes, paths) if not (args.skip_existing and exported(args.output_dir, s, expected[s]))]
    for s in scenes:
        if len(expected[s]["windows"]) > MAX_CHUNKS:
            raise ValueError(f"{s}: {len(expected[s]['windows'])} windows > --max-chunks {MAX_CHUNKS}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"logs": {}}
    manifest.update({
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
        "n_frames": N_FRAMES, "max_chunks": MAX_CHUNKS, "git": git_state(),
        "window_rule": "tools/gfm/blocks.py windows(K, 8) on keyframes of the reference camera",
    })
    if todo:
        from instant_nurec.cli import main as cli_main

        argv = ["--model", "pa-multiview", "--checkpoint", str(args.checkpoint), "--n-frames", str(N_FRAMES),
                "--max-chunks", str(MAX_CHUNKS), "--include-dynamic", "--output-dir", str(args.output_dir)]
        for p in todo:
            argv += ["--index-path", str(p)]
        before = blocks.N_INSTANCES
        with keyframe_blocks():
            rc = cli_main(argv)
        if blocks.N_INSTANCES == before:
            raise RuntimeError("the predict path did not build KeyframeBlocksPMTIndexDataset: the swap failed")
        if rc != 0:
            return rc
        manifest["argv"] = argv
    for s, p in zip(scenes, paths):
        manifest["logs"][s] = {"index": str(p), **expected[s], "run_id": chunk_plys(args.output_dir, s)[0].parents[2].name}
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
