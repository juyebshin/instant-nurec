"""Scene package of one AdvENT scene window for the world-x rendering engine (world-x ``docs/rendering-engine.md``,
section 3.1), built from an existing ``--index-path --include-dynamic`` export of the scene's log.

    python tools/scene_package.py build --scene-root ../advent/nuplan_data --scene 4 --export <scene.ply> \\
        --recon-index <2 Hz log.pkl> --eval-index <10 Hz sweeps log.pkl> --nuplan-db <dir with <log>.db> \\
        --checkpoint <ckpt> --out <packages>

writes ``<packages>/<scene_id>/``:

- ``scene/``: links to the export's ``.ply``, ``.dynamic.npz``, ``.sky.npz``, ``.cameras.npz``;
- ``recon_index.pkl`` / ``eval_index.pkl``: the 2 Hz and 10 Hz indexes cut to the window plus margins
  (``slice_index``); ``track_index`` in the manifest is the uncut 2 Hz index the association used, since the
  export's Gaussians were observed over the whole export, not only in the window;
- ``tracks/<token>/assoc.npy`` (the track's dynamic-Gaussian indices) and ``assoc_first_pass.npy`` (whether each
  came from the first, 1 m padded pass) for every index track with a Gaussian: the association of
  ``tools/track_edit.py`` (``associate``, both passes);
- ``tracks/<token>/observed.ply`` (``observed``, M1) and ``holes/<token>.ply`` (``holes``, M3), later steps:

      python tools/scene_package.py observed <package>
      python tools/scene_package.py holes <package>

- ``manifest.json``: scene, window, coverage, provenance, licences, per-track status.

``repose_basis_at`` / ``repose_at`` re-pose one track's Gaussians onto any box pose (snapshots mode).
"""

from __future__ import annotations

import argparse
import datetime
import json
import pickle
import sqlite3
import subprocess
import sys

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))
import track_edit

from instant_nurec.utils import se3 as lt
from instant_nurec.utils.geometry import quat_mult_xyzw, se3_matrix_to_tquat
from instant_nurec.utils.motion import associate_points_with_cuboid_tracks


REPO = Path(__file__).resolve().parents[1]
WINDOW_S = (-1.0, 8.0)  # AdvENT's 91-tick window around t0 (tick 10)
MARGIN_S = (2.0, 3.0)  # before (soft) and after (hard) the window
PARKED_M = 0.5  # a track whose logged box centre stays within this of its mean over the window is parked
VEHICLE = 0  # AdvENT's population: the vehicles of the CAT-K cache (advent/src/traffic_sim/scene.py:59)
ASSOC_CHUNK = 1 << 20  # Gaussians per association call; association is per Gaussian, so chunking changes nothing


def slice_index(index: dict, t_start_us: int, t_end_us: int) -> dict:
    """``index`` with ``frames`` (every camera), ``rig`` and ``tracks`` cut to ``t_start_us <= t <= t_end_us``;
    tracks with no pose left are dropped, everything else is kept."""
    def inside(t: np.ndarray) -> np.ndarray:
        return (t >= t_start_us) & (t <= t_end_us)

    out = {k: v for k, v in index.items() if k not in ("frames", "rig", "tracks")}
    out["frames"] = {cam: [f for f in frames if t_start_us <= int(f["t_us"]) <= t_end_us]
                     for cam, frames in index["frames"].items()}
    t = np.asarray(index["rig"]["timestamps_us"], np.int64)
    keep = inside(t)
    out["rig"] = {"timestamps_us": t[keep], "T_ego_world": np.asarray(index["rig"]["T_ego_world"])[keep]}
    out["tracks"] = {}
    for track_id, track in index["tracks"].items():
        t = np.asarray(track["timestamps_us"], np.int64)
        keep = inside(t)
        if keep.any():
            out["tracks"][track_id] = {**track, "timestamps_us": t[keep],
                                       "T_box_world": np.asarray(track["T_box_world"])[keep]}
    return out


def associate_all(positions: torch.Tensor, source_us: torch.Tensor, tracks,
                  padding: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> tuple[torch.Tensor, torch.Tensor]:
    """Each dynamic Gaussian's track index (-1: none), as ``track_edit.associate`` (both passes), and whether the
    first, ``padding``-padded pass found it."""
    full, first = [], []
    pad = torch.tensor(padding, device=positions.device)
    for s in range(0, len(positions), ASSOC_CHUNK):
        p, t = positions[s:s + ASSOC_CHUNK], source_us[s:s + ASSOC_CHUNK]
        full.append(track_edit.associate(p, t, tracks, padding))
        first.append(associate_points_with_cuboid_tracks(
            points=p, points_timestamps_us=t[:, None], points_dynamic_mask=None, cuboid_tracks=tracks,
            cuboids_dims_padding=pad).squeeze(-1).long())
    full, first = torch.cat(full), torch.cat(first)
    return full, (first == full) & (full >= 0)


def repose_basis_at(positions_src: torch.Tensor, rotations_wxyz: torch.Tensor,
                    T_src: lt.SE3) -> tuple[torch.Tensor, torch.Tensor]:
    """One track's Gaussians at their source time (positions (n, 3), wxyz rotations (n, 4)) and the box poses at
    those times (``T_src``, n) -> their box-frame positions ``T_src^-1 x`` and box-frame rotations (xyzw)."""
    inv = T_src.inv()
    return inv * positions_src, quat_mult_xyzw(inv.data[:, 3:], rotations_wxyz[:, [1, 2, 3, 0]])


def repose_at(basis: tuple[torch.Tensor, torch.Tensor], T_world_box_new: np.ndarray | torch.Tensor,
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """``repose_basis_at`` output and one new box pose (4x4, the export's world) -> the Gaussians' positions
    ``T_new T_src^-1 x`` (n, 3) and wxyz rotations turned with the box (n, 4)."""
    local, local_q = basis
    T = torch.as_tensor(T_world_box_new, dtype=torch.float64)
    new = lt.SE3(se3_matrix_to_tquat(T).to(local).expand(len(local), 7))
    return new * local, quat_mult_xyzw(new.data[:, 3:], local_q)[:, [3, 0, 1, 2]]


def track_basis(dynamic: dict, tracks, k: int, sel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``repose_basis_at`` for track ``k``'s Gaussians ``sel`` of an export's dynamic layer (tensors on one device:
    ``keyframe_positions`` (n, 3, 3), ``keyframe_timestamps_us`` (n, 3), ``rotations`` wxyz (n, 4))."""
    idx = torch.full((len(sel),), k, dtype=tracks.tracks_packinfo.dtype, device=sel.device)
    T_src = track_edit.track_poses(tracks, dynamic["keyframe_timestamps_us"][sel, 1], idx)
    return repose_basis_at(dynamic["keyframe_positions"][sel, 1], dynamic["rotations"][sel], T_src)


PLY_FLOATS = ("x", "y", "z", "rot_0", "rot_1", "rot_2", "rot_3", "scale_0", "scale_1", "scale_2", "opacity",
              "f_dc_0", "f_dc_1", "f_dc_2")
PLY_TYPES = {"float": "<f4", "uchar": "u1", "int": "<i4", "double": "<f8"}
SH_C0 = 0.28209479177387814


def write_gaussian_ply(path: Path, positions: np.ndarray, rotations_wxyz: np.ndarray, scales: np.ndarray,
                       densities: np.ndarray, rgb: np.ndarray, extra: dict[str, np.ndarray] | None = None) -> None:
    """Gaussians in the export's PLY convention: wxyz ``rot_*``, log ``scale_*``, logit ``opacity``, SH DC colour;
    ``extra``: more float properties by name."""
    n = len(positions)
    extra = extra or {}
    names = (*PLY_FLOATS, *extra)
    data = np.empty(n, dtype=[(f, "<f4") for f in names])
    d = np.clip(np.asarray(densities, np.float64).reshape(n), 1e-6, 1 - 1e-6)
    columns = [*np.asarray(positions).T, *np.asarray(rotations_wxyz).T, *np.log(np.asarray(scales)).T,
               np.log(d / (1 - d)), *((np.asarray(rgb) - 0.5) / SH_C0).T]
    for name, column in zip(names, [*columns, *extra.values()]):
        data[name] = column
    header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n" + \
        "".join(f"property float {f}\n" for f in names) + "end_header\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


def read_ply(path: Path) -> dict[str, np.ndarray]:
    """A binary little-endian PLY's vertex properties (``write_gaussian_ply`` or the export's own PLY) ->
    ``positions``, ``rotations`` (wxyz, normalised), ``scales``, ``densities``, ``rgb`` and the raw ``vertex``."""
    with open(path, "rb") as f:
        fields, n = [], 0
        while (line := f.readline().decode("ascii").strip()) != "end_header":
            parts = line.split()
            if parts[:2] == ["element", "vertex"]:
                n = int(parts[2])
            elif parts[0] == "property":
                fields.append((parts[2], PLY_TYPES[parts[1]]))
        v = np.frombuffer(f.read(), dtype=fields, count=n)
    rot = np.stack([v[f"rot_{i}"] for i in range(4)], -1).astype(np.float32)
    return {"positions": np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float32),
            "rotations": rot / np.linalg.norm(rot, axis=-1, keepdims=True),
            "scales": np.exp(np.stack([v[f"scale_{i}"] for i in range(3)], -1)).astype(np.float32),
            "densities": (1 / (1 + np.exp(-v["opacity"].astype(np.float64)))).astype(np.float32),
            "rgb": (np.stack([v[f"f_dc_{i}"] for i in range(3)], -1) * SH_C0 + 0.5).astype(np.float32), "vertex": v}


def static_road(ply: dict[str, np.ndarray], classes=(3, 5, 6), min_density: float = 0.1) -> np.ndarray:
    """World positions of the static layer's road Gaussians (KelvinSemanticClass ROAD, LANE, CROSSWALK)."""
    keep = np.isin(ply["vertex"]["semantic_class"], classes) & (ply["densities"] >= min_density)
    return ply["positions"][keep].astype(np.float64)


# road plane of the static layer (lift in world-x rendering/, observed.ply cleaning, hole fill) ----------
ROAD_CLASSES = (3, 5, 6)  # KelvinSemanticClass ROAD, LANE, CROSSWALK
MIN_ROAD = 50  # road plane fits on fewer road Gaussians are not used
MAX_RESIDUAL = 0.20  # m, RMS of the fit's inliers. The plan's 5 cm start value is below the thickness of this
# export's road layer: RMS 0.04-0.12 m on the logged ego footprints, 0.07-0.17 m on a driving car's (2026-12-01)
FIT_MAX_POINTS = 2000  # a plane fit uses at most this many road Gaussians (n reports all of them)
FIT_SCALE = (3.0, 2.0)  # plane-fit region = footprint length x 3, width x 2. In the footprint alone the fit's tilt
# follows the road layer's height steps between chunks: on slot11 log replay, forced off log, median |dpitch| vs the
# rig 0.96 deg (footprint) -> 0.34 deg (this region; with lift's pitch / roll anchor, |droll| 0.82 -> 0.11 deg)


def yaw_of(T: np.ndarray) -> float:
    return float(np.arctan2(T[1, 0], T[0, 0]))


def footprint_mask(xy: np.ndarray, cx: float, cy: float, yaw: float, length: float, width: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = xy[:, 0] - cx, xy[:, 1] - cy
    return (np.abs(c * dx + s * dy) <= length / 2) & (np.abs(-s * dx + c * dy) <= width / 2)


def box_corners(cx: float, cy: float, yaw: float, length: float, width: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    half = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * [length / 2, width / 2]
    return np.stack([cx + c * half[:, 0] - s * half[:, 1], cy + s * half[:, 0] + c * half[:, 1]], -1)


@dataclass
class Plane:
    """z = a x + b y + c, fitted on ``n`` inliers with RMS residual ``residual``."""

    a: float
    b: float
    c: float
    n: int
    residual: float

    def z(self, x: float, y: float) -> float:
        return self.a * x + self.b * y + self.c

    @property
    def ok(self) -> bool:
        return self.n >= MIN_ROAD and self.residual <= MAX_RESIDUAL


def fit_plane(points: np.ndarray) -> Plane:
    """Least-squares plane through ``points`` (m, 3), refitted (up to 3 times) without the points beyond 3 robust
    sigmas of the inliers' residuals."""
    if len(points) < 3:
        return Plane(0.0, 0.0, 0.0, len(points), np.inf)
    n_total = len(points)
    if n_total > FIT_MAX_POINTS:  # evenly spaced subset: the fit's cost, not its estimate, grows with the count
        points = points[np.linspace(0, n_total - 1, FIT_MAX_POINTS).astype(np.int64)]
    o = points.mean(0)
    p = points - o
    A = np.c_[p[:, :2], np.ones(len(p))]
    keep = np.ones(len(p), dtype=bool)
    for _ in range(3):
        coef = np.linalg.lstsq(A[keep], p[keep, 2], rcond=None)[0]
        r = p[:, 2] - A @ coef
        med = np.median(r[keep])
        sigma = 1.4826 * np.median(np.abs(r[keep] - med))
        new = np.abs(r - med) <= max(3 * sigma, 1e-3)
        if new.sum() < 3 or np.array_equal(new, keep):
            break
        keep = new
    coef = np.linalg.lstsq(A[keep], p[keep, 2], rcond=None)[0]
    r = p[keep, 2] - A[keep] @ coef
    a, b, c0 = coef
    return Plane(float(a), float(b), float(c0 + o[2] - a * o[0] - b * o[1]),
                 int(np.rint(keep.sum() * n_total / len(points))), float(np.sqrt(np.mean(r ** 2))))


def pose_on_plane(x: float, y: float, z: float, yaw: float, plane: Plane) -> np.ndarray:
    """The pose at (x, y, z) whose z axis is the plane's normal and whose x axis has planar heading ``yaw``."""
    c, s = np.cos(yaw), np.sin(yaw)
    ex = np.array([c, s, plane.a * c + plane.b * s])
    ez = np.array([-plane.a, -plane.b, 1.0])
    ex, ez = ex / np.linalg.norm(ex), ez / np.linalg.norm(ez)
    T = np.eye(4)
    T[:3, :3] = np.stack([ex, np.cross(ez, ex), ez], -1)
    T[:3, 3] = (x, y, z)
    return T


class RoadIndex:
    """The static layer's road Gaussians in a 2D grid of ``cell`` metres, for footprint queries."""

    def __init__(self, xyz: np.ndarray, cell: float = 1.0):
        self.cell = cell
        ij = np.floor(xyz[:, :2] / cell).astype(np.int64)
        self.lo = ij.min(0)
        ij -= self.lo
        self.ny = int(ij[:, 1].max()) + 1
        key = ij[:, 0] * self.ny + ij[:, 1]
        order = np.argsort(key, kind="stable")
        self.xyz, key = xyz[order], key[order]
        self.keys, self.starts, counts = np.unique(key, return_index=True, return_counts=True)
        self.ends = self.starts + counts

    def footprint(self, cx: float, cy: float, yaw: float, length: float, width: float) -> np.ndarray:
        corners = box_corners(cx, cy, yaw, length, width)
        lo = np.floor(corners.min(0) / self.cell).astype(np.int64) - self.lo
        hi = np.floor(corners.max(0) / self.cell).astype(np.int64) - self.lo
        ii, jj = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
        ok = (ii >= 0) & (jj >= 0) & (jj < self.ny)
        cells = (ii[ok] * self.ny + jj[ok]).ravel()
        pos = np.searchsorted(self.keys, cells)
        pos = pos[(pos < len(self.keys)) & (self.keys[np.minimum(pos, len(self.keys) - 1)] == cells)]
        if len(pos) == 0:
            return np.zeros((0, 3))
        pts = np.concatenate([self.xyz[s:e] for s, e in zip(self.starts[pos], self.ends[pos])])
        return pts[footprint_mask(pts[:, :2], cx, cy, yaw, length, width)]

    def plane(self, cx: float, cy: float, yaw: float, length: float, width: float) -> Plane:
        """Road plane around a footprint: fitted in the footprint scaled by ``FIT_SCALE``."""
        return fit_plane(self.footprint(cx, cy, yaw, length * FIT_SCALE[0], width * FIT_SCALE[1]))


def lidar_pc_timestamp(db: Path, token: str) -> int:
    """The nuPlan ``lidar_pc`` timestamp of ``token`` (as AdvENT's ``sensors.lidar_pc_timestamp``)."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        (timestamp,) = con.execute("select timestamp from lidar_pc where token = ?", (bytes.fromhex(token),)).fetchone()
    finally:
        con.close()
    return int(timestamp)


def scene_entry(scene_root: Path, num: int) -> tuple[dict, Path]:
    """The scene's ``scenes.json`` row and its CAT-K cache file."""
    with open(scene_root / "scenes.json") as f:
        meta = next(s for s in json.load(f) if int(s["num"]) == num)
    return meta, scene_root / "cache" / f"{num}_{meta['scene_id']}.pkl"


def population(catk_file: Path, track_tokens: dict) -> dict[str, str]:
    """AdvENT's simulated population of a scene without the ego: track_token -> agent name (the cache's vehicles,
    ``advent/src/traffic_sim/scene.py``; the ego is role column 0)."""
    with open(catk_file, "rb") as f:
        agent = pickle.load(f)["agent"]
    ego = int(agent["role"][:, 0].nonzero()[0, 0])
    out = {}
    for row, (agent_id, kind) in enumerate(zip(agent["id"].tolist(), agent["type"].tolist())):
        if row != ego and int(kind) == VEHICLE:
            out[track_tokens[str(int(agent_id))]] = str(int(agent_id))
    return out


def git_state(repo: Path) -> dict:
    run = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True,
                                    check=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


LICENCES = {  # world-x docs/rendering-engine.md section 8, as of 2026-12-01; nothing is decided here
    "instant-nurec checkpoint (fine-tune of the released weights)": "released weights under the NVIDIA Open Model "
        "License: not read here (instant-nurec/.claude/rules/data-licensing.md lists where the terms are)",
    "OpenScene / nuPlan data, MoGe-3 and Mask2Former-Vistas labels of the fine-tune": "as recorded in "
        "mapnn/docs/data-provenance.md (nuPlan :256, OpenScene :279); items it lists as unread stay unread",
    "nvdiffrast (sky)": "NVIDIA Source Code License, non-commercial research or evaluation (docs/environment.md); "
        "not read here",
    "AdvENT (scene, population, rollouts)": "CAT-K derivative, non-commercial; unpublished (advent/WORLD_X.md): known",
}


def build(args: argparse.Namespace) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta, catk_file = scene_entry(args.scene_root, args.scene)
    scene_id, log = meta["scene_id"], meta["log"]
    t0 = lidar_pc_timestamp(args.nuplan_db / f"{log}.db", meta["token"])
    window = [t0 + int(WINDOW_S[0] * 1e6), t0 + int(WINDOW_S[1] * 1e6)]
    span = [window[0] - int(MARGIN_S[0] * 1e6), window[1] + int(MARGIN_S[1] * 1e6)]
    out = args.out / scene_id
    (out / "scene").mkdir(parents=True, exist_ok=True)

    ply = args.export.resolve()
    stem = ply.with_suffix("").name
    for suffix in (".ply", ".dynamic.npz", ".sky.npz", ".cameras.npz"):
        target = out / "scene" / f"{stem}{suffix}"
        if not target.exists():
            target.symlink_to(ply.parent / f"{stem}{suffix}")
    cameras = np.load(ply.with_suffix(".cameras.npz"))
    world_origin = cameras["world_origin"].astype(np.float64)
    cam_t = cameras["timestamps_us"]
    covered = [int(cam_t.min()), int(cam_t.max())]
    coverage = {
        "export_context_span_us": covered,
        "hard_ok": bool(covered[0] <= window[0] and covered[1] >= span[1]),
        "pre_window_margin_s": round((window[0] - covered[0]) / 1e6, 3),
        "post_window_margin_s": round((covered[1] - window[1]) / 1e6, 3),
        "rule": "hard: the export's context frames cover the window and 3 s after it; soft: 2 s before it (>= 0 s)",
    }
    if not coverage["hard_ok"]:
        raise SystemExit(f"{ply} covers {covered}, not the window {window} plus 3 s after it")

    with open(args.recon_index, "rb") as f:
        recon = pickle.load(f)
    with open(args.eval_index, "rb") as f:
        evaluation = pickle.load(f)
    for name, index in (("recon_index", recon), ("eval_index", evaluation)):
        with open(out / f"{name}.pkl", "wb") as f:
            pickle.dump(slice_index(index, *span), f)

    dynamic = np.load(ply.with_suffix(".dynamic.npz"))
    if int(dynamic["n_layers"]) != 1:
        raise SystemExit(f"expected 1 dynamic layer, got {int(dynamic['n_layers'])}")
    tracks, labels = track_edit.load_tracks(recon, world_origin, device)
    positions = torch.as_tensor(dynamic["layer_0_keyframe_positions"][:, 1], device=device)
    source_us = torch.as_tensor(dynamic["layer_0_keyframe_timestamps_us"][:, 1], device=device)
    full, first = associate_all(positions, source_us, tracks)
    full, first = full.cpu().numpy(), first.cpu().numpy()
    source_us = source_us.cpu().numpy()

    pop = population(catk_file, meta["track_tokens"])
    per_track = {}
    for k, token in enumerate(tracks.tracks_id):
        sel = np.flatnonzero(full == k)
        track = recon["tracks"][token]
        t = np.asarray(track["timestamps_us"], np.int64)
        in_window = (t >= window[0]) & (t <= window[1])
        centres = np.asarray(track["T_box_world"])[in_window, :3, 3]
        parked = (bool(np.linalg.norm(centres[:, :2] - centres[:, :2].mean(0), axis=1).max() <= PARKED_M)
                  if len(centres) >= 2 else None)
        per_track[token] = {
            "label": labels[k], "dims": [float(v) for v in track["dims"]], "simulated": token in pop,
            "agent": pop.get(token), "n_gaussians": len(sel), "n_first_pass": int(first[sel].sum()),
            "parked": parked, "logged_in_window": bool(in_window.any()),
            "seen_us": [int(source_us[sel].min()), int(source_us[sel].max())] if len(sel) else None,
        }
        if len(sel):
            (out / "tracks" / token).mkdir(parents=True, exist_ok=True)
            np.save(out / "tracks" / token / "assoc.npy", sel.astype(np.int64))
            np.save(out / "tracks" / token / "assoc_first_pass.npy", first[sel])

    n = len(full)
    associated = int((full >= 0).sum())
    parked_dynamic = [t for t, v in per_track.items() if v["parked"] and v["label"] == "vehicle"
                      and v["n_gaussians"] >= 100]
    manifest = {
        "scene_id": scene_id, "scene_num": int(meta["num"]), "log": log, "token": meta["token"], "t0_us": t0,
        "origin_utm": meta["origin_utm"], "world_origin": world_origin.tolist(),
        "window_us": window, "package_span_us": span, "margins_s": list(MARGIN_S), "coverage": coverage,
        "scene": {"ply": f"scene/{stem}.ply", "export": str(ply.parent)},
        "recon_index": "recon_index.pkl", "eval_index": "eval_index.pkl",
        "track_index": str(Path(args.recon_index).resolve()),
        "eval_index_source": str(Path(args.eval_index).resolve()),
        "catk_file": str(catk_file.resolve()),
        "checkpoint": {"path": str(args.checkpoint), "exists": Path(args.checkpoint).is_file(),
                       "run": args.checkpoint.parent.parent.name, "step": args.checkpoint_step,
                       "note": "the export does not record its checkpoint; taken from the export folder name "
                               "(openscene-overfit10-frozen-outside-1000) and the run's checkpoints"},
        "instant_nurec": {**git_state(REPO), "note": "the checkpoint was trained with uncommitted cross-window and "
                          "encoder-tuning code (docs/PMT_FINETUNE.md section 4)"},
        "motion_source": {
            "measured_associated_share": round(associated / max(n, 1), 4),
            "n_dynamic_gaussians": n, "n_associated": associated,
            "parked_vehicle_tracks_in_dynamic_layer": len(parked_dynamic),
            "reading": "parked vehicles have dynamic Gaussians, as learned motion gives (world-model.md:65-67)"
                       if parked_dynamic else "no parked vehicle in the dynamic layer",
        },
        "association": {"padding_m": [1.0, 1.0, 1.0], "passes": "both (track_edit.associate)",
                        "self_box_skip_m": track_edit.SELF_BOX_RIG_DIST_M},
        "population": pop,
        "licences": LICENCES,
        "tracks": per_track,
        "built": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{scene_id}: t0 {t0}, window {window}, {n:,} dynamic Gaussians, {associated / max(n, 1):.1%} associated "
          f"with {int((np.bincount(full[full >= 0]) > 0).sum())} tracks; {len(pop)} simulated vehicles; "
          f"{len(parked_dynamic)} parked vehicle tracks with dynamic Gaussians -> {out}")
    return out


def load_package(pkg: Path, device: torch.device) -> tuple[dict, dict, object, dict]:
    """manifest, dynamic layer tensors (on ``device``), the track_index tracks and their per-token index."""
    manifest = json.loads((pkg / "manifest.json").read_text())
    npz = np.load(pkg / manifest["scene"]["ply"].replace(".ply", ".dynamic.npz"))
    dynamic = {name: torch.as_tensor(npz[f"layer_0_{name}"], device=device) for name in
               ("keyframe_positions", "keyframe_timestamps_us", "rotations", "scales", "rgb", "max_densities")}
    with open(manifest["track_index"], "rb") as f:
        index = pickle.load(f)
    tracks, _ = track_edit.load_tracks(index, np.asarray(manifest["world_origin"]), device)
    return manifest, dynamic, tracks, {token: k for k, token in enumerate(tracks.tracks_id)}


def rig_positions(manifest: dict) -> dict[int, np.ndarray]:
    """The track index's rig (rear axle) positions by time, in the export's world."""
    with open(manifest["track_index"], "rb") as f:
        rig = pickle.load(f)["rig"]
    origin = np.asarray(manifest["world_origin"])
    return {int(t): np.asarray(T, np.float64)[:3, 3] - origin for t, T in zip(rig["timestamps_us"], rig["T_ego_world"])}


def box_pose_at(tracks, k: int, t_us: int) -> np.ndarray:
    """Track ``k``'s box pose (4x4, the export's world) at ``t_us``, held outside its span."""
    from instant_nurec.utils.geometry import tquat_to_se3_matrix

    device = tracks.tracks_poses.data.device
    pose = track_edit.track_poses(tracks, torch.tensor([t_us], device=device),
                                  torch.tensor([k], dtype=tracks.tracks_packinfo.dtype, device=device))
    return tquat_to_se3_matrix(pose.data.cpu(), unbatch=False).numpy()[0].astype(np.float64)


def source_planes(tracks, k: int, source_us: np.ndarray, road: RoadIndex) -> dict[int, tuple[np.ndarray, Plane]]:
    """Per source time of a track's Gaussians: its box pose and the road plane fitted around the box there."""
    dims = tracks.cuboids_dims[k].cpu().numpy().astype(np.float64)
    out = {}
    for t in np.unique(source_us):
        T = box_pose_at(tracks, k, int(t))
        out[int(t)] = (T, road.plane(T[0, 3], T[1, 3], yaw_of(T), dims[0], dims[1]))
    return out


def observed_gaussians(dynamic: dict, tracks, k: int, sel: torch.Tensor, road: RoadIndex, voxel: float,
                       margin: float, floor: float, merge: str = "view", rig: dict[int, np.ndarray] | None = None,
                       ) -> dict:
    """Track ``k``'s Level 2 Gaussians: ``sel`` (its dynamic Gaussians) in the box frame at their source time,
    cropped to the box (``margin`` around it) and to ``floor`` above its bottom face, the face turned onto the road
    plane fitted around the box at the source time (the level one where no plane fits: nuPlan boxes have no pitch,
    so on a grade part of the road would be inside a level box), densities at their maximum, then merged:
    ``view`` (default) per ``voxel`` within each source time (one snapshot per view, each Gaussian tagged ``views``:
    the box-frame unit direction from the box to the rig at its source time, ``rig`` = ``rig_positions``, and
    ``view_us``: that source time),
    ``mean`` per ``voxel`` over all source times (``KelvinStaticLayer.voxelize``; the plan's Level 2 merge, which
    stacks snapshots that do not line up: see ``observed``).
    Returns ``layer`` (KelvinStaticLayer, box frame), ``keep`` (over ``sel``), ``inverse`` (kept -> merged),
    ``source`` (kept, world, at source time), ``source_us`` (kept) and ``planes`` (``source_planes``)."""
    from instant_nurec.primitives.kelvin_primitive import KelvinStaticLayer

    local, local_q = track_basis(dynamic, tracks, k, sel)
    half = tracks.cuboids_dims[k].to(local) / 2
    source = dynamic["keyframe_positions"][sel][:, 1].double().cpu().numpy()
    source_us = dynamic["keyframe_timestamps_us"][sel][:, 1].cpu().numpy()
    above = (local[:, 2] + half[2]).double().cpu().numpy()  # above the level bottom face
    planes = source_planes(tracks, k, source_us, road)
    for t, (T, plane) in planes.items():
        if plane.ok:
            g = source_us == t
            n = np.array([-plane.a, -plane.b, 1.0]) / np.linalg.norm([-plane.a, -plane.b, 1.0])
            above[g] = (source[g] - (T[:3, 3] - float(half[2]) * n)) @ n
    keep = ((local[:, :2].abs() <= half[:2] + margin).all(-1) & (local[:, 2] <= half[2] + margin)
            & torch.as_tensor(above >= floor, device=local.device))
    density = dynamic["max_densities"][sel][:, 0]
    layer = KelvinStaticLayer(positions=local[keep], densities=density[keep, None],
                              rotations=local_q[keep][:, [3, 0, 1, 2]], scales=dynamic["scales"][sel][keep],
                              rgb=dynamic["rgb"][sel][keep])
    _, inverse = torch.unique((local[keep] / voxel).round().int(), dim=0, return_inverse=True)
    views = view_us = None
    if not keep.any():
        inverse = torch.arange(0, device=local.device)
    elif merge == "view":
        kept_us = dynamic["keyframe_timestamps_us"][sel][keep, 1]
        parts, view_rows, view_us = [], [], []
        inverse = torch.empty(int(keep.sum()), dtype=torch.long, device=local.device)
        for t in torch.unique(kept_us).tolist():
            g = torch.where(kept_us == t)[0]
            _, inv = torch.unique((layer.positions[g] / voxel).round().int(), dim=0, return_inverse=True)
            inverse[g] = inv + sum(len(p) for p in parts)
            part = layer.mask(g).voxelize(voxel)
            T = planes[int(t)][0]
            d = T[:3, :3].T @ (rig[int(t)] - T[:3, 3])
            parts.append(part)
            view_rows.append(np.tile(d / np.linalg.norm(d), (len(part), 1)))
            view_us.append(np.full(len(part), int(t), np.int64))
        layer = KelvinStaticLayer.concatenate(parts)
        views = np.concatenate(view_rows).astype(np.float32)
        view_us = np.concatenate(view_us)
    else:
        layer = layer.voxelize(voxel)
    keep_np = keep.cpu().numpy()
    return {"layer": layer, "views": views, "view_us": view_us, "keep": keep, "inverse": inverse,
            "source": source[keep_np],
            "source_us": source_us[keep_np], "planes": planes}


def observed(args: argparse.Namespace) -> None:
    """M1, Level 2: ``tracks/<token>/observed.ply`` for every vehicle track with an associated Gaussian
    (``observed_gaussians``), box frame: metric, x forward, y left, z up, origin at the box centre. With the default
    ``view`` merge each Gaussian carries ``view_x / view_y / view_z``; a renderer draws the snapshots whose view is
    nearest the current one (drawing every snapshot at once stacks misaligned surfaces: on 5 slot11 tracks, 1.1 to
    3.5 dB below the per-chunk dynamic layer at held-out ticks; the 2 nearest views: within 0.1 dB, 2026-12-01)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pkg = args.package
    manifest, dynamic, tracks, k_of = load_package(pkg, device)
    road = RoadIndex(static_road(read_ply(pkg / manifest["scene"]["ply"])))
    rig = rig_positions(manifest)
    stats = {}
    for token, info in manifest["tracks"].items():
        if info["label"] != "vehicle" or info["n_gaussians"] == 0:
            continue
        sel = torch.as_tensor(np.load(pkg / "tracks" / token / "assoc.npy"), device=device)
        out = observed_gaussians(dynamic, tracks, k_of[token], sel, road, args.voxel, args.margin, args.floor,
                                 args.merge, rig)
        merged = out["layer"]
        stats[token] = {"n_assoc": len(sel), "n_in_box": int(out["keep"].sum()), "n_out": len(merged.positions),
                        "road_planes_fitted": sum(p.ok for _, p in out["planes"].values()),
                        "source_times": len(out["planes"])}
        if len(merged.positions):
            views = out["views"]
            write_gaussian_ply(pkg / "tracks" / token / "observed.ply", merged.positions.cpu().numpy(),
                               torch.nn.functional.normalize(merged.rotations, dim=-1).cpu().numpy(),
                               merged.scales.cpu().numpy(), merged.densities.cpu().numpy(), merged.rgb.cpu().numpy(),
                               None if views is None else {
                                   "view_x": views[:, 0], "view_y": views[:, 1], "view_z": views[:, 2],
                                   "view_s": (out["view_us"] - int(manifest["t0_us"])) / 1e6})
            stats[token]["n_views"] = 0 if views is None else len(np.unique(views, axis=0))
    manifest["observed"] = {"merge": args.merge, "voxel_m": args.voxel, "margin_m": args.margin, "floor_m": args.floor,
                            "frame": "box: metric, x forward, y left, z up, origin at the box centre", "tracks": stats}
    (pkg / "manifest.json").write_text(json.dumps(manifest, indent=1))
    n_in, n_out = sum(v["n_in_box"] for v in stats.values()), sum(v["n_out"] for v in stats.values())
    print(f"observed.ply for {sum(v['n_out'] > 0 for v in stats.values())} vehicle tracks: {n_in:,} Gaussians in "
          f"their boxes -> {n_out:,} after the {args.voxel} m merge")


def quat_z_to(n: np.ndarray) -> np.ndarray:
    """wxyz quaternions turning +z onto the unit normals ``n`` (m, 3)."""
    z = np.array([0.0, 0.0, 1.0])
    q = np.concatenate([1.0 + n @ z[:, None], np.cross(np.broadcast_to(z, n.shape), n)], -1)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def holes(args: argparse.Namespace) -> None:
    """M3: ``holes/<token>.ply`` for every parked simulated vehicle track: flat road Gaussians on a ``spacing`` grid
    over the whole logged footprint and ``margin`` around it, on the road plane fitted around it (the box's bottom
    face where none fits); colours: mean of the ``k`` nearest static road Gaussians outside it. The export's world
    frame. Measured on slot11's hidden parked car (rendering/checks/m3.py iii): leaving out grid points within
    ``spacing`` of a static road Gaussian left up to 13 % of the footprint pixels below opacity 0.5 (those Gaussians are
    sparse); a 0.25 m margin left the far edge row of a distant footprint at 0.24-0.49; 0.5 m covers it."""
    from scipy.spatial import cKDTree

    pkg = args.package
    manifest = json.loads((pkg / "manifest.json").read_text())
    ply = read_ply(pkg / manifest["scene"]["ply"])
    keep = np.isin(ply["vertex"]["semantic_class"], ROAD_CLASSES) & (ply["densities"] >= 0.1)
    road_xyz, road_rgb = ply["positions"][keep].astype(np.float64), ply["rgb"][keep]
    road = RoadIndex(road_xyz)
    with open(manifest["track_index"], "rb") as f:
        index = pickle.load(f)
    origin = np.asarray(manifest["world_origin"])
    lo, hi = manifest["window_us"]  # the span the parked flag is measured on
    stats = {}
    for token, info in manifest["tracks"].items():
        if not (info["simulated"] and info["parked"] and info["label"] == "vehicle"):
            continue
        track = index["tracks"][token]
        t = np.asarray(track["timestamps_us"])
        T = np.asarray(track["T_box_world"], np.float64)[(t >= lo) & (t <= hi)]
        T = T[len(T) // 2].copy()
        T[:3, 3] -= origin
        length, width, height = (float(v) for v in track["dims"])
        yaw = yaw_of(T)
        plane = road.plane(T[0, 3], T[1, 3], yaw, length, width)
        if not plane.ok:  # the bottom face, level
            plane = Plane(0.0, 0.0, float(T[2, 3] - height / 2), 0, 0.0)
        g = np.arange(-0.5, 0.5 + 1e-9, args.spacing / (length + 2 * args.margin)) * (length + 2 * args.margin)
        h = np.arange(-0.5, 0.5 + 1e-9, args.spacing / (width + 2 * args.margin)) * (width + 2 * args.margin)
        u, v = (a.ravel() for a in np.meshgrid(g, h, indexing="ij"))
        c, s_ = np.cos(yaw), np.sin(yaw)
        xy = np.stack([T[0, 3] + c * u - s_ * v, T[1, 3] + s_ * u + c * v], -1)
        xyz = np.c_[xy, plane.a * xy[:, 0] + plane.b * xy[:, 1] + plane.c]
        outside = ~footprint_mask(road_xyz[:, :2], T[0, 3], T[1, 3], yaw, length + 2 * args.margin,
                                  width + 2 * args.margin)
        ring = cKDTree(road_xyz[outside, :2])
        _, nn = ring.query(xyz[:, :2], k=args.k)
        rgb = road_rgb[outside][nn].mean(1)
        normal = np.array([-plane.a, -plane.b, 1.0]) / np.linalg.norm([-plane.a, -plane.b, 1.0])
        n = len(xyz)
        if n:
            write_gaussian_ply(pkg / "holes" / f"{token}.ply", xyz, quat_z_to(np.tile(normal, (n, 1))),
                               np.tile([args.spacing * 0.75, args.spacing * 0.75, 0.02], (n, 1)),
                               np.full(n, args.density), rgb)
        stats[token] = {"n_gaussians": n, "plane_fitted": plane.n > 0}
    manifest["holes"] = {"spacing_m": args.spacing, "margin_m": args.margin, "k": args.k, "density": args.density,
                         "tracks": stats}
    (pkg / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"holes for {sum(v['n_gaussians'] > 0 for v in stats.values())} of {len(stats)} parked simulated vehicles, "
          f"{sum(v['n_gaussians'] for v in stats.values()):,} Gaussians")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="package of one AdvENT scene from an existing export")
    b.add_argument("--scene-root", type=Path, required=True, help="AdvENT nuPlan scene root (scenes.json, cache/)")
    b.add_argument("--scene", type=int, required=True, help="scene number in scenes.json")
    b.add_argument("--export", type=Path, required=True, help="the export's <log>.ply (sidecars next to it)")
    b.add_argument("--recon-index", type=Path, required=True, help="the 2 Hz index the export was made from")
    b.add_argument("--eval-index", type=Path, required=True, help="the 10 Hz sweeps index of the same log")
    b.add_argument("--nuplan-db", type=Path, required=True, help="folder with <log>.db")
    b.add_argument("--checkpoint", type=Path, required=True)
    b.add_argument("--checkpoint-step", type=int, required=True)
    b.add_argument("--out", type=Path, required=True, help="packages root")
    o = sub.add_parser("observed", help="M1: tracks/<token>/observed.ply of every vehicle track")
    o.add_argument("package", type=Path)
    o.add_argument("--voxel", type=float, default=0.04, help="merge voxel [m]")
    o.add_argument("--margin", type=float, default=0.15, help="crop margin around the box [m]")
    o.add_argument("--floor", type=float, default=0.10, help="crop above the box's bottom face [m]")
    o.add_argument("--merge", choices=("view", "mean"), default="view",
                   help="view: one merged snapshot per source time, drawn by view direction (observed_gaussians)")
    h = sub.add_parser("holes", help="M3: holes/<token>.ply of every parked simulated vehicle")
    h.add_argument("package", type=Path)
    h.add_argument("--spacing", type=float, default=0.08, help="grid spacing [m]")
    h.add_argument("--margin", type=float, default=0.5, help="around the logged footprint [m]")
    h.add_argument("--k", type=int, default=16, help="road Gaussians outside the footprint averaged per colour")
    h.add_argument("--density", type=float, default=0.95)
    args = p.parse_args()
    if args.command == "build":
        build(args)
    elif args.command == "observed":
        observed(args)
    elif args.command == "holes":
        holes(args)


if __name__ == "__main__":
    main()
