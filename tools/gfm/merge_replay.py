"""Offline ownership merge of the per-window B0 export, with source attribution (G-05b plan Step 1a / 1b).

1a. F0's merge pruning on the per-window export (which is already density-pruned at > 0.01 by the CLI):
    ``compute_frustum_ownership_mask`` with ``max_diff_m`` 5, each window's frustums from its ``cameras.npz``
    (``pinhole_parameters(K, wh)`` + c2w). Frustum set per window: all T x V context views, the shifted last window
    included, which is F0's rule (PMT ``scripts/inurec_road_prune.py``: "its cameras are all T x V context views of
    the window (the shifted last window included)"); ``--last-window-frustums readout`` gives the plan's variant
    (the last window's read-out frames only) for comparison. Static layer only; the dynamic layer is a plain
    concatenation, as ``KelvinPrimitiveMerge`` does, each Gaussian tagged with its window.
1b. Source attribution. A window's static Gaussians are in ascending (view, row, col) order (ascending
    ``torch.where`` over the context pixels, then only masking and a rigid transform), and each centre lies on its
    pixel's ray. Each Gaussian is projected into every context view under the pinhole convention (j + 0.5 - cx)/fx;
    "on a pixel centre" = fractional offset < 0.02 px in x and y. Views are assigned in order (stay in the current
    view while the Gaussian is on one of its pixel centres, else move to the next view where it is) and a Gaussian
    counts as confirmed if it is on a pixel centre of its assigned view. Gate: >= 99.9 % confirmed per scene. On
    pass, the shifted last window keeps only the Gaussians of its read-out frames (F0's exact read-out) and
    ``src_view`` / ``src_pixel`` are stored; on fail the frustum rule alone stands and the duplicate share is
    reported.

Output: ``outputs/gfm/merged/<scene>/merged.npz`` (static Gaussians in window order with window_id, src_* fields;
dynamic layer arrays with window_id; the frames of every window) and ``replay.json`` (counts, gate, offsets).

    python tools/gfm/merge_replay.py --scenes scene-0002,scene-0315
"""

from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

import numba
import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.gfm import blocks
from tools.gfm.common import REPO, chunk_plys, read_scenes


OFFSET_TOL_PX = 0.02
GATE = 0.999
MAX_DIFF_M = 5.0


def load_window(ply: Path, device: torch.device) -> dict:
    from tools.gfm.lift import load_dynamic, load_ply

    cams = {k: v for k, v in np.load(ply.with_suffix(".cameras.npz")).items()}
    return {"static": load_ply(ply, device), "dynamic": load_dynamic(ply.with_suffix(".dynamic.npz"), device),
            "cameras": cams, "ply": ply}


def project(positions: torch.Tensor, c2w: np.ndarray, K: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Continuous pixel coordinates under (j + 0.5 - cx) / fx, i.e. pixel j's centre at x = j; returns x, y, z."""
    dev = positions.device
    w2c = torch.as_tensor(np.linalg.inv(c2w), dtype=torch.float64, device=dev)
    p = positions.double() @ w2c[:3, :3].T + w2c[:3, 3]
    z = p[:, 2]
    x = K[0, 0] * p[:, 0] / z + K[0, 2] - 0.5
    y = K[1, 1] * p[:, 1] / z + K[1, 2] - 0.5
    return x, y, z


@numba.njit(cache=True)
def _assign_views(hits: np.ndarray, n_views: int) -> tuple[np.ndarray, np.ndarray]:
    """Order-based view assignment: stay in the current view while its bit is set, else jump to the next set bit
    above it. Returns (view per Gaussian, confirmed)."""
    n = hits.shape[0]
    view = np.empty(n, np.int32)
    ok = np.zeros(n, np.bool_)
    cur = 0
    for i in range(n):
        h = hits[i]
        if (h >> cur) & 1:
            ok[i] = True
        else:
            for v in range(cur + 1, n_views):
                if (h >> v) & 1:
                    cur = v
                    ok[i] = True
                    break
        view[i] = cur
    return view, ok


def attribute_sources(positions: torch.Tensor, cams: dict, chunk: int = 4_000_000) -> dict:
    """1b for one window: per Gaussian the assigned view, its pixel (row, col), the fractional offsets there, and
    whether it is confirmed; plus the share whose pixel index ascends within its view."""
    n, n_views = len(positions), len(cams["c2w"])
    if n_views > 63:
        raise ValueError(f"{n_views} views do not fit the int64 hit mask")
    hits = torch.zeros(n, dtype=torch.int64, device=positions.device)
    for v in range(n_views):
        w, h = (int(x) for x in cams["wh"][v])
        for a in range(0, n, chunk):
            x, y, z = project(positions[a:a + chunk], cams["c2w"][v], cams["K"][v])
            on = ((z > 0) & ((x - x.round()).abs() < OFFSET_TOL_PX) & ((y - y.round()).abs() < OFFSET_TOL_PX)
                  & (x.round() >= 0) & (x.round() < w) & (y.round() >= 0) & (y.round() < h))
            hits[a:a + chunk] |= on.long() << v
    view, ok = _assign_views(hits.cpu().numpy(), n_views)
    row = np.zeros(n, np.int32)
    col = np.zeros(n, np.int32)
    off = np.zeros((n, 2), np.float32)
    for v in np.unique(view):
        m = np.nonzero(view == v)[0]
        x, y, _ = project(positions[torch.as_tensor(m, device=positions.device)], cams["c2w"][v], cams["K"][v])
        x, y = x.cpu().numpy(), y.cpu().numpy()
        col[m], row[m] = np.round(x).astype(np.int32), np.round(y).astype(np.int32)
        off[m, 0], off[m, 1] = np.abs(x - np.round(x)), np.abs(y - np.round(y))
    lin = row.astype(np.int64) * 100_000 + col
    same = view[1:] == view[:-1]
    ascending = float((lin[1:][same] > lin[:-1][same]).mean()) if same.any() else 1.0
    return {"view": view, "row": row, "col": col, "offset": off, "confirmed": ok, "ascending_share": ascending}


def frame_positions(cams: dict) -> np.ndarray:
    """Per context view, the frame's position within the window (rank of its timestamp among its camera's views)."""
    names, t = cams["camera"].astype(str), cams["timestamps_us"]
    pos = np.zeros(len(names), np.int32)
    for c in np.unique(names):
        m = np.nonzero(names == c)[0]
        pos[m[np.argsort(t[m], kind="stable")]] = np.arange(len(m))
    return pos


def frustums(cams: dict, views: np.ndarray, device: torch.device) -> list:
    from instant_nurec.datasets.pmt_index import pinhole_parameters
    from instant_nurec.predict.primitive_merge import CameraFrustum
    from ncore.sensors import CameraModel

    out = []
    for v in views:
        c2w = torch.as_tensor(cams["c2w"][v], dtype=torch.float32, device=device)
        model = CameraModel.from_parameters(pinhole_parameters(cams["K"][v], tuple(int(x) for x in cams["wh"][v])),
                                            device=device)
        out.append(CameraFrustum(camera_model=model, poses_T_startend=torch.stack([c2w, c2w])))
    return out


def replay_scene(scene: str, export_dir: Path, out_dir: Path, device: torch.device, last_window_frustums: str,
                 n_frames: int = 8) -> dict:
    from instant_nurec.predict.primitive_merge import compute_frustum_ownership_mask

    plys = chunk_plys(export_dir, scene)
    windows = [load_window(p, device) for p in plys]
    k = len({int(t) for t, c in zip(windows[0]["cameras"]["timestamps_us"], windows[0]["cameras"]["camera"])
             if str(c) == str(windows[0]["cameras"]["camera"][0])})
    ref = str(windows[0]["cameras"]["camera"][0])
    n_kf = len({int(t) for w in windows for t, c in zip(w["cameras"]["timestamps_us"], w["cameras"]["camera"])
                if str(c) == ref})
    wins = blocks.windows(n_kf, n_frames)
    if len(wins) != len(windows) or k != n_frames:
        raise ValueError(f"{scene}: {len(windows)} chunks / {k} frames per window vs windows({n_kf}, {n_frames})")

    report = {"scene": scene, "export": [str(p) for p in plys], "n_keyframes": n_kf,
              "windows": [{"start": s, "readout": r} for s, r in wins], "last_window_frustums": last_window_frustums}
    # 1b: source attribution per window
    attrib = []
    for wi, w in enumerate(windows):
        a = attribute_sources(w["static"].positions, w["cameras"])
        attrib.append(a)
    n_all = sum(len(a["view"]) for a in attrib)
    confirmed = sum(int(a["confirmed"].sum()) for a in attrib) / max(n_all, 1)
    offsets = np.concatenate([a["offset"][a["confirmed"]] for a in attrib])
    gate = confirmed >= GATE
    report["attribution"] = {
        "n_static": n_all, "confirmed_share": confirmed, "gate": GATE, "passed": bool(gate),
        "ascending_share_min": min(a["ascending_share"] for a in attrib),
        "offset_px_quantiles": {q: [float(x) for x in np.quantile(offsets, float(q), axis=0)]
                                for q in ("0.5", "0.9", "0.99", "0.999")} if len(offsets) else None,
        "per_window_confirmed": [float(a["confirmed"].mean()) for a in attrib],
    }
    # read-out: on gate pass, the shifted last window keeps only its read-out frames' Gaussians
    keep_readout = []
    for wi, (w, a, (start, ro)) in enumerate(zip(windows, attrib, wins)):
        pos = frame_positions(w["cameras"])
        readout_pos = {r - start for r in ro}
        if gate:
            keep_readout.append(np.isin(pos[a["view"]], list(readout_pos)))
        else:
            keep_readout.append(np.ones(len(a["view"]), bool))
    report["readout_drop"] = [float(1 - m.mean()) for m in keep_readout]

    # 1a: ownership on the (read-out) static sets
    frs = []
    for wi, (w, (start, ro)) in enumerate(zip(windows, wins)):
        views = np.arange(len(w["cameras"]["c2w"]))
        if last_window_frustums == "readout" and wi == len(wins) - 1 and len(ro) < n_frames:
            views = views[np.isin(frame_positions(w["cameras"]), [r - start for r in ro])]
        frs.append(frustums(w["cameras"], views, device))
    static_parts, n_own_drop = [], []
    for wi, (w, a, kr) in enumerate(zip(windows, attrib, keep_readout)):
        pos = w["static"].positions
        own = compute_frustum_ownership_mask(wi, pos, frs, MAX_DIFF_M).cpu().numpy()
        keep = own & kr
        n_own_drop.append(float(1 - own[kr].mean()) if kr.any() else 0.0)
        g = w["static"].subset(torch.as_tensor(np.nonzero(keep)[0], device=device))
        part = {
            "positions": g.positions.cpu().numpy(), "quats": g.quats.cpu().numpy(),
            "scales": g.scales.cpu().numpy(), "opacities": g.opacities.cpu().numpy(),
            "rgb": g.rgb.cpu().numpy(), "semantic": g.semantic.cpu().numpy().astype(np.uint8),
            "normals": None if g.normals is None else g.normals.cpu().numpy(),
            "window_id": np.full(int(keep.sum()), wi, np.int16),
            "src_index": np.nonzero(keep)[0].astype(np.int64),  # row in the window's PLY (lifting carries it)
            "src_view": a["view"][keep].astype(np.int16), "src_row": a["row"][keep].astype(np.int16),
            "src_col": a["col"][keep].astype(np.int16), "src_confirmed": a["confirmed"][keep],
            "src_t_us": w["cameras"]["timestamps_us"][a["view"][keep]].astype(np.int64),
            "src_cam": w["cameras"]["camera"].astype(str)[a["view"][keep]],
        }
        static_parts.append(part)
    report["ownership_drop"] = n_own_drop
    static = {k: (None if static_parts[0][k] is None else np.concatenate([p[k] for p in static_parts]))
              for k in static_parts[0]}
    report["n_static_merged"] = len(static["positions"])

    dyn = {}
    dyn_parts = [(wi, w["dynamic"]) for wi, w in enumerate(windows) if w["dynamic"] is not None]
    if dyn_parts:
        fields = ("rotations", "scales", "rgb", "max_densities", "keyframe_positions", "keyframe_timestamps_us")
        for f in fields:
            dyn[f"dyn_{f}"] = np.concatenate([getattr(d, f).cpu().numpy() for _, d in dyn_parts])
        dyn["dyn_window_id"] = np.concatenate([np.full(len(d), wi, np.int16) for wi, d in dyn_parts])
        dyn["dyn_falloff"] = np.array([bool(d.falloff) for _, d in dyn_parts]).all()
        if any(d.motion_time_bounds_us is not None for _, d in dyn_parts):
            raise NotImplementedError("motion_time_bounds_us in a dynamic layer (cuboid tracks): not in nuScenes")
    report["n_dynamic"] = len(dyn.get("dyn_window_id", []))

    frames = {f"w{wi}_{k}": w["cameras"][k] for wi, w in enumerate(windows)
              for k in ("c2w", "K", "wh", "camera", "timestamps_us")}
    out = out_dir / scene
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "merged.npz", **{f"static_{k}": v for k, v in static.items() if v is not None}, **dyn, **frames,
             n_windows=len(windows), world_origin=windows[0]["cameras"]["world_origin"],
             windows_start=np.array([s for s, _ in wins]), readout=np.array(
                 [r for _, ro in wins for r in ro]), readout_window=np.array([wi for wi, (_, ro) in enumerate(wins)
                                                                              for _ in ro]))
    (out / "replay.json").write_text(json.dumps(report, indent=1))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", required=True)
    parser.add_argument("--export-dir", type=Path, default=REPO / "outputs/gfm/b0_export")
    parser.add_argument("--out-dir", type=Path, default=REPO / "outputs/gfm/merged")
    parser.add_argument("--last-window-frustums", choices=("all", "readout"), default="all")
    args = parser.parse_args()
    device = torch.device("cuda")
    failed = 0
    for scene in read_scenes(args.scenes):
        r = replay_scene(scene, args.export_dir, args.out_dir, device, args.last_window_frustums)
        a = r["attribution"]
        failed += not a["passed"]
        print(f"{'PASS' if a['passed'] else 'FAIL'} {scene}: 1b confirmed {a['confirmed_share']:.5f} "
              f"(gate {GATE}), ascending >= {a['ascending_share_min']:.5f}, offset p99 {a['offset_px_quantiles']['0.99']}"
              f"; read-out drop {np.round(r['readout_drop'], 3).tolist()}; ownership drop "
              f"{np.round(r['ownership_drop'], 3).tolist()}; static {r['n_static_merged']:,}, dynamic {r['n_dynamic']:,}",
              flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
