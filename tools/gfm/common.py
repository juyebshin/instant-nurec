"""Shared helpers for tools/gfm: repo paths, scene lists, index lookup, provenance (file hash, git state)."""

from __future__ import annotations

import hashlib
import subprocess

from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
# Pitch-integrated ego z (tools/index_export/pitch_z.py) since 2026-12-05; nusc_io.load_nusc patches the devkit poses
# the same way, so LiDAR and Gaussians share one frame. The z = 0 run (data/index/geo/nusc) is in outputs/gfm_z0.
INDEX_DIRS = (REPO / "data/index/geo/nusc_pitchz/val", REPO / "data/index/geo/nusc_pitchz/train")
B0_CHECKPOINT = REPO / "checkpoints/training/pmt-geo-av2-nusc-waymo-2ep/checkpoints/epoch=epoch=02-step=step=2576.ckpt"
B0_STEP = 2576
CLASS_LIST = REPO / "tools/gfm/classes/class_list_v2.yaml"  # SAM3 prompts v2 (user decision 2026-12-04); names as v0
SAM3_CACHE = Path("/home1/irteam/data/gfm/sam3_cache_v2")  # sam3_cache.py output for CLASS_LIST (v0: sam3_cache, v1: _v1)


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_state(repo: Path = REPO) -> dict:
    """HEAD SHA, whether the tree is dirty against HEAD, and the sha256 of that diff."""
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    diff = subprocess.run(["git", "-C", str(repo), "diff", "HEAD"], capture_output=True, check=True).stdout
    return {"sha": sha, "dirty": bool(diff), "diff_sha256": hashlib.sha256(diff).hexdigest() if diff else None}


def index_path(scene: str) -> Path:
    """The geo-split index pickle of a nuScenes scene (geo-val first, then geo-train)."""
    for d in INDEX_DIRS:
        p = d / f"{scene}.pkl"
        if p.exists():
            return p
    raise FileNotFoundError(f"{scene}: no index pickle in {[str(d) for d in INDEX_DIRS]}")


def read_scenes(arg: str) -> list[str]:
    """A scene list file (one name per line, # comments) or comma-separated names."""
    p = Path(arg)
    if p.is_file():
        return [s.strip() for s in p.read_text().splitlines() if s.strip() and not s.startswith("#")]
    return [s.strip() for s in arg.split(",") if s.strip()]


def chunk_plys(export_dir: Path, scene: str) -> list[Path]:
    """The per-window PLYs of ``scene`` under an export dir (``<run id>/ply/nusc-<scene>/nusc-<scene>_chunk{i}.ply``),
    in window order. If several runs exported the scene, the newest run's set."""
    found = list(Path(export_dir).glob(f"*/ply/nusc-{scene}/nusc-{scene}_chunk*.ply"))
    if not found:
        raise FileNotFoundError(f"{scene}: no chunk PLY under {export_dir}")
    runs = {p.parents[2] for p in found}
    run = max(runs, key=lambda r: max(p.stat().st_mtime for p in found if p.parents[2] == r))
    plys = [p for p in found if p.parents[2] == run]
    return sorted(plys, key=lambda p: int(p.stem.rsplit("_chunk", 1)[1]))
