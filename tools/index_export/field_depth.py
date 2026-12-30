"""OpenScene depth labels re-fitted to accumulated LiDAR; unsupported or conflicting pixels masked (2026-12-17).

The OpenScene MoGe-3 labels (``data/moge3/align_depth/openscene``) are DVGT's per-image affine of MoGe-3, fitted to the
frame's own LiDAR with 1/z weights. They are short beyond 40 m and disagree across cameras and frames. This re-fits
each keyframe label to the static LiDAR of keyframes i-W .. i+W of its index run, own sweep included, and writes it
with every pixel the LiDAR does not support set to 0 (unknown). The loader and every depth consumer already ignore 0:
the context distance and distance-gradient losses, the render distance loss, the depth-derived normals, the outside
reprojection loss. The one consumer that reads 0 as something else is the outside-supervision observed-space check
(``training/cross_window.py::observed_space_mask``), which counts a 0 pixel as seen, as it does sky.

Per image (camera, keyframe i), on the label's own depth grid:
  1. LiDAR of keyframes i-W .. i+W (navsim ``lidar2global``), minus points inside annotated boxes near each sweep's
     time (+0.5 m), plus the image's own sweep with nothing removed, z-buffered (nearest) and see-through filtered (a
     return with a nearer one within 7x7 px is dropped). The unfiltered own sweep puts what is present now in front of
     the accumulated points. Without it, a mover the segmentation does not call MOVABLE (an LED billboard truck,
     labelled OTHERS) was seen through: on 41 sampled runs, 2.8 % of kept static-class labels under 10 m lay beyond
     1.5x a held-out return of the own sweep, against 0.8 % for the original labels and 0.8 % with it. For MOVABLE
     pixels, the own sweep alone, filtered the same way (the accumulated sweeps hold no movers, so without it 92 % of
     MOVABLE pixels under 10 m would be masked);
  2. fit pixels: LiDAR, label and a static M2F class (OTHERS, ROAD, LANE, CROSSWALK, BOUNDARY), or MOVABLE with an
     own-sweep return;
  3. curve: log z = a + b u + c u^2 with u = log label, IRLS-L1, each range bin weighted equally, tangent-linear outside
     the fitted u range;
  4. residual field: log(z / curve) of the fit pixels, Gaussian-convolved (sigma 12 px on 846x476) within 10 log-depth
     slices of the label and normalised by the convolved fit mask; sup = fit pixels within reach, blend = sup / (sup +
     0.5);
  5. label = curve * exp(blend * residual). Written as 0: blend < ``--min-blend``, sky, values outside [1, 150] m, and
     every pixel of an image with fewer than 50 fit pixels;
  6. conflict with the LiDAR: per pixel, the mean |log(z_j / label_j)| of the fit returns the residual field averaged
     into it (same Gaussian and slices). Above ``--max-conflict`` (0.15) the pixel is written as 0: there the returns
     mix depths (see-over at near objects, halos at poles and trunks, glass, foliage) and the label lies between them;
  7. ``--quality-filter``: every pixel of an image flagged ``use_lidar_proj_depth`` in the given parquet is written as
     0. The frame stays in the index, so frame sampling is unchanged. The script passes
     ``openscene_lvpgh_field.parquet`` (``quality_filter.py``, 2026-12-18): DVGT's per-image filter (thresholds
     ``openscene_moge3``) reduced to the criteria whose flagged images have worse field labels (MoGe-3's raw abs rel /
     delta vs the own LiDAR, the alignment's scale, LiDAR count); DVGT's own parquet ``openscene_lvpgh.parquet`` also
     works.

Evaluation (gitignored ``outputs/merge_diag/label_consistency/RESULTS.md``, 11 OpenScene runs, CAM_F0/L0/R0, own sweep
held out there): where the LiDAR reaches, the bias against the held-out sweep at 80-150 m goes from -19 % to -5 %.
Where it does not (support < 0.1: 2.1 % of static label pixels, 22 % at 80-150 m, the tops of far buildings and
trees), the re-fit is no better than the original and less consistent across views, hence the mask. The default
``--min-blend 0.9`` keeps only fully anchored pixels: on the 11 runs those are more consistent than the original
labels on every median (80-150 m: same camera 0.5 s apart 3.4 -> 2.5 %, two cameras 13.8 -> 5.0 %). The band
0.5-0.9 at 80-150 m (14 % of those pixels) is twice as inconsistent as the original for the same camera, with heavy
tails, and the context distance loss is L1 in metres out to 300 m, where far errors dominate. At 0.9, the full export
of the 443 train runs (2026-12-17) masks 4.9 % of label pixels: 48.7 % at 80-150 m, 10.4 % at 40-80 m, 1.3-4.3 % nearer.

A visual check (RESULTS.md "Visual check") showed LiDAR artifacts that a held-out-LiDAR score cannot see, because the
held-out sweep has them too: see-over at near objects (a pickup's edge 3.0 -> 6.6 m), halos at poles (background
24.5 -> 9.0 m), glass and foliage pushed farther. Step 6 removes the mixed-depth ones. On 37 runs, conflict > 0.15 is
8.2 % of kept pixels (5.0 % at 1-10 m, 22 % at 80-150 m) and covers the pickup band and a shop window in the figures.
It cannot see a region where the LiDAR is wrong in the same way throughout (a halo holding only pole returns). Images
that DVGT's filter fails have more conflict (12.8 vs 7.6 % of kept pixels) and are 11.7 % of the front3 keyframes.

``--srnv`` (2026-12-25, default off; without it every output is as before). Against each keyframe's own sweep the
default labels are 1.5-3 % short at 10-80 m on CAM_F0. Two causes (``outputs/merge_diag/label_consistency/short_bias/
RESULTS.md``): the see-through filter on the accumulated LiDAR, and per-sweep pose pitch errors (median 3.9 mrad). The
flag changes step 1 in two ways:
  - every sweep, and each camera with its own sweep, is rotated about its ego y axis by delta = PITCH_K (road grade
    from the rig path - pose pitch) + PITCH_C, fitted on the LiDAR-road pitch errors of the 10 E2 train logs; no LiDAR
    fit per log;
  - static pixels: road classes (ROAD / LANE / CROSSWALK / BOUNDARY) are not see-through tested; pixels the raw M2F
    mask calls vegetation (Vistas v2 id 64) keep the full test; the rest are tested only where the window's nearest
    return is nearer than 20 m. The MOVABLE path is unchanged (own sweep, full test).
RESULTS.md "Vegetation see-through test", arm Pp+Srnv, CAM_F0 only, every other step as here, bias vs the own sweep at
10-20 / 20-40 / 40-80 m:
  - 10 E2 train logs: -1.5 / -3.1 / -3.0 % -> -0.6 / -1.2 / -1.3 %;
  - 10 logs not used to design it: -0.8 / -1.7 / -2.1 % -> -0.4 / -0.7 / -0.8 %.
  - Cost: 3-5 points fewer kept label pixels at 20 m and beyond, mostly non-vegetation mid-range pixels the conflict
    mask then removes. On vegetation the labels stay about 1-2 % short.
  - Not checked: CAM_L0 / R0, roll.

Output: labels under ``--label-root/<index run>/<camera>/<image>.png`` (DVGT's log-encoded uint16 codec, as
``pmt_index.read_log_depth`` reads), and per input pickle a copy in ``--out-dir`` with ``frames[cam][k]["depth"]``
pointing at them and a ``depth_labels`` provenance dict. Cameras not in ``--cams`` get ``depth = None``, so the copy
never mixes the two label sets. Nothing else in the pickle changes.

    python tools/index_export/field_depth.py --index data/index/geo/openscene_sweeps/train \\
        --out-dir data/index/geo/openscene_sweeps_field/train --label-root data/moge3/field_depth/openscene \\
        --cams CAM_F0,CAM_L0,CAM_R0 --max-conflict 0.15 \\
        --quality-filter data/moge3/meta/moge_pred_filter_parquet/openscene_lvpgh_field.parquet \\
        --jobs 24   # as the script
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
import time
import traceback

from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from PIL import Image, PngImagePlugin
from scipy.ndimage import gaussian_filter, minimum_filter


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from instant_nurec.datasets.pmt_index import read_log_depth, undistort_image


OPENSCENE = Path("data/openscene")
STATIC = np.zeros(256, bool)
STATIC[[0, 3, 5, 6, 7]] = True  # OTHERS, ROAD, LANE, CROSSWALK, BOUNDARY (the index's 8-class LUT)
SKY = 2
MOVABLE = 4
RANGE_BINS = [1, 10, 20, 40, 80, 150.01]
Z_MIN, Z_MAX = 1.0, 150.0  # DVGT's label range
BOX_PAD_M = 0.5
BOX_DT_US = 300_000
SIGMA_PX = 12.0  # residual field, on the 846x476 depth grid
N_SLICES = 10
W0 = 0.5  # support at which the residual field is half blended in
MIN_FIT_PX = 50
# --srnv (2026-12-25, default off): pose-only pitch correction of every sweep, and a see-through test that skips road,
# keeps the full test on vegetation and elsewhere runs only where the window's nearest return is nearer than SRNV_NEAR_M
ROADISH = np.zeros(256, bool)
ROADISH[[3, 5, 6, 7]] = True  # ROAD, LANE, CROSSWALK, BOUNDARY
VEG_ID = 64  # Mapillary Vistas v2 nature--vegetation, the raw M2F id (the 8-class LUT folds it into OTHERS)
SRNV_NEAR_M = 20.0
# delta = PITCH_K (road grade - pose pitch) + PITCH_C, rad: least squares on the LiDAR-road pitch errors of 1,390
# sweeps of the 10 E2 train logs (short_bias/RESULTS.md, pitch_per_sweep.parquet)
PITCH_K, PITCH_C = 0.5308219243382883, 0.00046982957704071215
PITCH_GRADE_M, PITCH_GRADE_MIN_M = 15.0, 10.0  # grade over +-15 m of travelled path; none below 10 m (stopped)


def read_pcd(path) -> np.ndarray:
    with open(path, "rb") as f:
        raw = f.read()
    head, data = raw.split(b"DATA binary\n", 1)
    n = int(next(ln for ln in head.decode().splitlines() if ln.startswith("POINTS")).split()[1])
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "u1"), ("l", "u1"), ("r", "u1")])
    a = np.frombuffer(data[: n * dt.itemsize], dt)
    return np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)


def project(X_world: np.ndarray, T_world_cam: np.ndarray, K: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    """World points -> nearest z per pixel of the (W*H,) grid, 0 where empty."""
    T = np.linalg.inv(T_world_cam)
    Xc = X_world @ T[:3, :3].T + T[:3, 3]
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * Xc[:, 0] / z + K[0, 2]
        v = K[1, 1] * Xc[:, 1] / z + K[1, 2]
    w, h = wh
    ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
    ok = (z > 0.5) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    pix, z = vi[ok] * w + ui[ok], z[ok]
    order = np.lexsort((z, pix))
    pix, z = pix[order], z[order]
    first = np.ones(len(pix), bool)
    first[1:] = pix[1:] != pix[:-1]
    buf = np.zeros(w * h)
    buf[pix[first]] = z[first]
    return buf


def see_through(buf: np.ndarray, wh: tuple[int, int], k: int = 7, tol: float = 1.1) -> np.ndarray:
    """Drop returns with a nearer return within k x k (points seen through gaps from the roof)."""
    w, h = wh
    b = buf.reshape(h, w)
    mn = minimum_filter(np.where(b > 0, b, np.inf), size=k)
    return np.where((b > 0) & (b <= mn * tol), b, 0.0).ravel()


def see_through_near(buf: np.ndarray, wh: tuple[int, int], near_m: float, k: int = 7, tol: float = 1.1) -> np.ndarray:
    """``see_through``, but a return is dropped only where its window's nearest return is nearer than ``near_m``."""
    w, h = wh
    b = buf.reshape(h, w)
    mn = minimum_filter(np.where(b > 0, b, np.inf), size=k)
    return np.where((b > 0) & ((b <= mn * tol) | (mn >= near_m)), b, 0.0).ravel()


def pitch_deltas(index: dict, metas: dict, key_t: list[int]) -> np.ndarray:
    """Per keyframe sweep, the pitch correction PITCH_K (grade - pitch) + PITCH_C (rad): grade = the slope of the rig
    path's height over +-PITCH_GRADE_M of travelled distance, pitch = the sweep's navsim ``ego2global`` pitch. Where the
    rig moved less than PITCH_GRADE_MIN_M it is interpolated over the keyframes (PITCH_C if it never moved)."""
    P = np.asarray(index["rig"]["T_ego_world"], np.float64)
    ts, xyz = np.asarray(index["rig"]["timestamps_us"]), P[:, :3, 3]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1))]
    d = np.full(len(key_t), np.nan)
    for j, t in enumerate(key_t):
        i = int(np.abs(ts - t).argmin())
        w = np.abs(s - s[i]) <= PITCH_GRADE_M
        if np.ptp(s[w]) < PITCH_GRADE_MIN_M:
            continue
        grade = np.arctan(np.polyfit(s[w] - s[i], xyz[w, 2], 1)[0])
        pitch = np.arcsin(np.asarray(metas[t]["ego2global"], np.float64)[2, 0])
        d[j] = PITCH_K * (grade - pitch) + PITCH_C
    ok = np.isfinite(d)
    return np.interp(np.arange(len(key_t)), np.flatnonzero(ok), d[ok]) if ok.any() else np.full(len(key_t), PITCH_C)


def pitch_rot(delta: float) -> np.ndarray:
    """Rotation about the ego y axis with z' = z + delta x (small-angle exact form)."""
    c, s = np.cos(delta), np.sin(delta)
    R = np.eye(4)
    R[0, 0], R[0, 2], R[2, 0], R[2, 2] = c, -s, s, c
    return R


def static_lidar(points: list[np.ndarray], times: list[int], tracks: dict, origin: np.ndarray) -> list[np.ndarray]:
    """Per sweep: its points minus those inside any annotated box near the sweep's time (+BOX_PAD_M)."""
    out = []
    for pts, t in zip(points, times):
        keep = np.ones(len(pts), bool)
        for tr in tracks.values():
            ts = np.asarray(tr["timestamps_us"])
            k = int(np.abs(ts - t).argmin())
            if abs(int(ts[k]) - t) > BOX_DT_US:
                continue
            T = np.asarray(tr["T_box_world"][k], np.float64).copy()
            T[:3, 3] -= origin
            Ti = np.linalg.inv(T)
            local = pts @ Ti[:3, :3].T + Ti[:3, 3]
            keep &= ~np.all(np.abs(local) <= np.asarray(tr["dims"], np.float64) / 2 + BOX_PAD_M, axis=1)
        out.append(pts[keep])
    return out


def irls_l1(A: np.ndarray, y: np.ndarray, w: np.ndarray, iters: int = 8) -> np.ndarray:
    x = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
    for _ in range(iters):
        ww = w / np.maximum(np.abs(A @ x - y), 1e-3)
        x = np.linalg.lstsq(A * np.sqrt(ww)[:, None], y * np.sqrt(ww), rcond=None)[0]
    return x


def bin_weights(z: np.ndarray) -> np.ndarray:
    """Each range bin weighted equally."""
    b = np.digitize(z, RANGE_BINS) - 1
    w = np.zeros(len(z))
    for k in range(len(RANGE_BINS) - 1):
        m = b == k
        if m.any():
            w[m] = 1.0 / m.sum()
    return w


def fit_field(L: np.ndarray, zl: np.ndarray, m: np.ndarray, wh: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """L: label z (W*H,), 0 = none; zl: LiDAR z-buffer (W*H,); m: fit mask. -> (re-fitted label, blend); blend None
    when the image has fewer than MIN_FIT_PX fit pixels (label returned unchanged)."""
    out = L.copy()
    valid = L > 0
    if m.sum() < MIN_FIT_PX:
        return out, None
    u, v = np.log(L[m]), np.log(zl[m])
    a, b, c = irls_l1(np.stack([np.ones_like(u), u, u * u], 1), v, bin_weights(zl[m]))
    lo, hi = np.percentile(u, [1, 99])

    def curve(uu):  # quadratic inside [lo, hi], tangent-linear outside
        uc = np.clip(uu, lo, hi)
        return a + b * uc + c * uc * uc + (b + 2 * c * uc) * (uu - uc)

    uL = np.log(np.where(valid, L, 1.0))
    base = curve(uL)
    w_, h_ = wh
    res = np.zeros(L.size)
    res[m] = v - curve(u)
    edges = np.linspace(np.log(1.0), np.log(150.0), N_SLICES + 1)
    corr, sup = np.zeros(L.size), np.zeros(L.size)
    sl = np.clip(np.digitize(uL, edges) - 1, 0, N_SLICES - 1)
    for k in range(N_SLICES):
        mk = (m & (sl == k)).astype(np.float64)
        if mk.sum() < 5:
            continue
        num = gaussian_filter((res * mk).reshape(h_, w_), SIGMA_PX).ravel()
        den = gaussian_filter(mk.reshape(h_, w_), SIGMA_PX).ravel()
        px = valid & (sl == k)
        corr[px] = num[px] / np.maximum(den[px], 1e-9)
        sup[px] = den[px] * (2 * np.pi * SIGMA_PX**2)  # ~ fit pixels within reach
    blend = sup / (sup + W0)
    out[valid] = np.exp(base + blend * corr)[valid]
    return out, blend


def fit_conflict(L: np.ndarray, zl: np.ndarray, m: np.ndarray, F: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    """Per pixel, the mean |log(z_j / F_j)| of the fit returns j that the residual field averaged into it (same
    Gaussian and depth slices as ``fit_field``; F_j is the re-fitted label at the return's own pixel). Near 0 where
    those returns agree with the smooth label; high where they mix depths. NaN where no slice has 5 fit returns."""
    w_, h_ = wh
    valid = L > 0
    uL = np.log(np.where(valid, L, 1.0))
    edges = np.linspace(np.log(1.0), np.log(150.0), N_SLICES + 1)
    sl = np.clip(np.digitize(uL, edges) - 1, 0, N_SLICES - 1)
    e = np.zeros(L.size)
    e[m] = np.abs(np.log(zl[m] / F[m]))
    out = np.full(L.size, np.nan)
    for k in range(N_SLICES):
        mk = (m & (sl == k)).astype(np.float64)
        if mk.sum() < 5:
            continue
        num = gaussian_filter((e * mk).reshape(h_, w_), SIGMA_PX).ravel()
        den = gaussian_filter(mk.reshape(h_, w_), SIGMA_PX).ravel()
        px = valid & (sl == k)
        out[px] = num[px] / np.maximum(den[px], 1e-12)
    return out


_QUALITY: dict[str, bool] | None = None


def quality_flags(path: Path) -> dict[str, bool]:
    """A per-image filter (``use_lidar_proj_depth``: the image failed it), keyed by <log>/<camera>/<image>."""
    global _QUALITY
    if _QUALITY is None:
        import pandas as pd

        df = pd.read_parquet(path, columns=["filename", "use_lidar_proj_depth"])
        flags = df.use_lidar_proj_depth.astype(bool)
        _QUALITY = dict(zip(df.filename.map(lambda f: str(Path(f).with_suffix(""))), flags))
    return _QUALITY


def quality_filter_meta(path: Path) -> dict | None:
    """The thresholds ``quality_filter.py`` stores in its parquet (None for DVGT's own parquet)."""
    import pyarrow.parquet as pq

    meta = pq.read_schema(path).metadata or {}
    return json.loads(meta[b"quality_filter"]) if b"quality_filter" in meta else None


def write_log_depth(path: Path, z: np.ndarray) -> None:
    """DVGT's codec (``tools/moge_labels/utils/io.py``): 0 unknown, 1..65534 log-spaced over [near, far]."""
    ok = z > 0
    raw = np.zeros(z.shape, np.uint16)
    if ok.any():
        near = float(z[ok].min())
        far = max(near * 1.1, float(z[ok].max()))
        raw[ok] = 1 + np.round(np.log(z[ok] / near) / np.log(far / near) * 65533).clip(0, 65533).astype(np.uint16)
    else:
        near, far = 1e-5, 150.0
    info = PngImagePlugin.PngInfo()
    info.add_text("near", str(near))
    info.add_text("far", str(far))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(raw).save(path, pnginfo=info)


def export_run(src: Path, out_dir: Path, label_root: Path, cams: list[str] | None, window: int,
               min_blend: float, max_conflict: float, quality_filter: Path | None, srnv: bool = False) -> dict:
    with open(src, "rb") as f:
        index = pickle.load(f)
    run = src.stem
    log = run.rsplit("_", 1)[0]
    with open(OPENSCENE / "navsim_logs/trainval" / f"{log}.pkl", "rb") as f:
        metas = {int(m["timestamp"]): m for m in pickle.load(f)}
    cams = [c for c in index["cameras"] if cams is None or c in cams]
    ts_rig, poses = np.asarray(index["rig"]["timestamps_us"]), np.asarray(index["rig"]["T_ego_world"], np.float64)
    origin = poses[0][:3, 3].copy()
    key_t = sorted({f["t_us"] for c in cams for f in index["frames"][c] if f["depth"]})
    raw_pts = []
    for t in key_t:
        m = metas[t]
        L2W = np.asarray(m["lidar2global"], np.float64)
        p = read_pcd(OPENSCENE / "sensor_blobs/all_sensor_blobs" / m["lidar_path"])
        raw_pts.append(p @ L2W[:3, :3].T + (L2W[:3, 3] - origin))
    lid = static_lidar(raw_pts, key_t, index.get("tracks", {}), origin)
    if srnv:  # every sweep rotated about its own ego frame by its pitch delta; each camera moves with its own sweep
        dlt = pitch_deltas(index, metas, key_t)
        M = []
        for j, t in enumerate(key_t):
            T = np.asarray(metas[t]["ego2global"], np.float64).copy()
            T[:3, 3] -= origin
            M.append(T @ pitch_rot(dlt[j]) @ np.linalg.inv(T))
        lid = [x @ Mj[:3, :3].T + Mj[:3, 3] for Mj, x in zip(M, lid)]
        raw_pts = [x @ Mj[:3, :3].T + Mj[:3, 3] for Mj, x in zip(M, raw_pts)]
    lut = index["semantic_lut"]
    new = copy.deepcopy(index)
    # by original label z: labelled, kept after the support mask, after the conflict mask, kept (after the image filter)
    counts = np.zeros((4, len(RANGE_BINS) - 1), np.int64)
    n_img = n_unfit = n_failed = 0
    flags = quality_flags(quality_filter) if quality_filter else None
    for c in index["cameras"]:
        if c not in cams:
            for f in new["frames"][c]:
                f["depth"] = None
            continue
        cam = index["cameras"][c]
        K, wh = np.asarray(cam["depth_grid"]["K"], np.float64), tuple(cam["depth_grid"]["wh"])
        T_cam_ego = np.asarray(cam["T_cam_ego"], np.float64)
        for k, fr in enumerate(index["frames"][c]):
            if not fr["depth"]:
                continue
            t = fr["t_us"]
            i = key_t.index(t)
            T_wc = poses[int(np.abs(ts_rig - t).argmin())] @ T_cam_ego
            T_wc[:3, 3] -= origin
            if srnv:
                T_wc = M[i] @ T_wc
            L = read_log_depth(fr["depth"]).astype(np.float64)
            assert L.shape[::-1] == wh, (fr["depth"], L.shape, wh)
            seg = cv2.imread(fr["seg"], cv2.IMREAD_UNCHANGED) if fr["seg"] else None
            cls = lut[seg] if fr["seg"] else np.full(L.shape, 255, np.uint8)
            if cls.shape != L.shape:  # M2F masks are on the raw image
                cls = undistort_image(cls, cam["distortion"], K, wh, cv2.INTER_NEAREST, 255)
            if srnv:
                veg = (seg == VEG_ID).astype(np.uint8) if fr["seg"] else np.zeros(L.shape, np.uint8)
                if veg.shape != L.shape:
                    veg = undistort_image(veg, cam["distortion"], K, wh, cv2.INTER_NEAREST, 0)
                veg = veg.ravel() > 0
            L[cls == SKY] = 0.0
            L, cls = L.ravel(), cls.ravel()
            pts = np.concatenate(lid[max(0, i - window): i + window + 1])
            movable = cls == MOVABLE
            # static pixels: accumulated static LiDAR plus the own sweep unfiltered, so an object present now (a mover
            # the segmentation calls OTHERS) hides the accumulated points behind it instead of being seen through
            if srnv:  # road untested, vegetation the full test, elsewhere only below SRNV_NEAR_M
                b = project(np.concatenate([pts, raw_pts[i]]), T_wc, K, wh)
                b = np.where(ROADISH[cls], b, np.where(veg, see_through(b, wh), see_through_near(b, wh, SRNV_NEAR_M)))
                zl = np.where(movable, see_through(project(raw_pts[i], T_wc, K, wh), wh), b)
            else:
                zl = np.where(movable, see_through(project(raw_pts[i], T_wc, K, wh), wh),
                              see_through(project(np.concatenate([pts, raw_pts[i]]), T_wc, K, wh), wh))
            fit = (zl > 0) & (L > 0) & (STATIC[cls] | movable)
            F, blend = fit_field(L, zl, fit, wh)
            stages = []
            if blend is None:
                n_unfit += 1
                F = np.zeros_like(L)
                stages = [F, F]
            else:
                con = fit_conflict(L, zl, fit, F, wh)
                F[(blend < min_blend) | (F < Z_MIN) | (F > Z_MAX)] = 0.0
                stages.append(F.copy())
                F[con > max_conflict] = 0.0  # NaN (no fit returns in reach) compares False; blend masks those
                stages.append(F.copy())
            if flags is not None:
                key = "/".join(Path(fr["depth"]).with_suffix("").parts[-3:])
                if flags[key]:  # KeyError: an image the filter list does not cover is an error, not a pass
                    n_failed += 1
                    F = np.zeros_like(L)
            zb = np.digitize(L, RANGE_BINS) - 1
            for b in range(len(RANGE_BINS) - 1):
                sel = (L > 0) & (zb == b)
                counts[0, b] += int(sel.sum())
                for r, x in enumerate(stages + [F]):
                    counts[r + 1, b] += int((sel & (x > 0)).sum())
            dst = label_root / run / c / (Path(fr["depth"]).stem + ".png")
            write_log_depth(dst, F.reshape(L.shape[0] // wh[0], wh[0]).astype(np.float32))
            new["frames"][c][k]["depth"] = str(dst.resolve())
            n_img += 1
    new["depth_labels"] = {
        "method": "field", "script": "tools/index_export/field_depth.py", "date": "2026-12-17",
        "source_index": str(src.resolve()), "window_keyframes": window, "own_sweep": True, "movable_own_sweep": True,
        "static_own_sweep_unfiltered": True, "min_blend": min_blend, "sigma_px": SIGMA_PX, "n_slices": N_SLICES,
        "w0": W0, "z_range_m": [Z_MIN, Z_MAX], "cameras": cams, "max_conflict": max_conflict,
        "quality_filter": str(Path(quality_filter).resolve()) if quality_filter else None,
        "quality_filter_rule": "images with use_lidar_proj_depth in quality_filter are written all 0",
        "quality_filter_meta": quality_filter_meta(quality_filter) if quality_filter else None,
    }
    if srnv:
        new["depth_labels"]["srnv"] = {
            "date": "2026-12-25", "pitch_k": PITCH_K, "pitch_c_rad": PITCH_C, "pitch_grade_m": PITCH_GRADE_M,
            "pitch_delta_median_mrad": float(np.median(dlt) * 1e3), "see_through_skip_classes": [3, 5, 6, 7],
            "see_through_full_vistas_ids": [VEG_ID], "see_through_near_m": SRNV_NEAR_M,
            "evaluation": "outputs/merge_diag/label_consistency/short_bias/RESULTS.md 'Vegetation see-through test', "
                          "arm Pp+Srnv"}
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f".{src.name}.tmp"
    with open(tmp, "wb") as f:  # moved into place: an interrupted run never leaves a truncated pickle
        pickle.dump(new, f)
    os.replace(tmp, out_dir / src.name)
    return {"run": run, "images": n_img, "unfit": n_unfit, "failed_quality": n_failed, "labelled": counts[0].tolist(),
            "kept_support": counts[1].tolist(), "kept_conflict": counts[2].tolist(), "kept": counts[3].tolist()}


def _job(args):
    src, kw = args
    t0 = time.time()
    try:
        r = export_run(src, **kw)
        r["seconds"] = round(time.time() - t0, 1)
        return r
    except Exception:  # noqa: BLE001 - one failed run is logged and the pool goes on
        return {"run": src.stem, "error": traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", required=True, help="OpenScene index pickle, or a directory of them")
    ap.add_argument("--out-dir", required=True, help="directory for the index copies")
    ap.add_argument("--label-root", required=True, help="root for the re-fitted label PNGs")
    ap.add_argument("--cams", default=None, help="comma list (default: every camera in the index)")
    ap.add_argument("--window", type=int, default=6, help="keyframes each side (2 Hz: 6 = +-3 s)")
    ap.add_argument("--min-blend", type=float, default=0.9, help="pixels with less LiDAR support are written as 0")
    ap.add_argument("--max-conflict", type=float, default=0.15,
                    help="pixels whose averaged LiDAR returns misfit the label by more (mean |log|) are written as 0")
    ap.add_argument("--quality-filter", default=None,
                    help="filter parquet (use_lidar_proj_depth per image, quality_filter.py or DVGT's); failed images "
                         "are written all 0")
    ap.add_argument("--srnv", action="store_true",
                    help="default off: pose-only pitch correction of every sweep, and a see-through test that skips "
                         "road, keeps the full test on vegetation and runs elsewhere only below 20 m (see the "
                         "module docstring)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--skip-existing", action="store_true", help="skip runs whose index copy exists")
    args = ap.parse_args()
    src = Path(args.index)
    files = sorted(src.glob("*.pkl")) if src.is_dir() else [src]
    out_dir = Path(args.out_dir)
    if args.skip_existing:
        files = [f for f in files if not (out_dir / f.name).exists()]
    kw = {"out_dir": out_dir, "label_root": Path(args.label_root), "cams": args.cams.split(",") if args.cams else None,
          "window": args.window, "min_blend": args.min_blend, "max_conflict": args.max_conflict,
          "quality_filter": Path(args.quality_filter) if args.quality_filter else None, "srnv": args.srnv}
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    print(f"{len(files)} runs, {args.jobs} jobs", flush=True)
    log = out_dir / "field_depth_log.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_err = 0
    with Pool(args.jobs) as pool, open(log, "a") as fl:
        for r in pool.imap_unordered(_job, [(f, kw) for f in files]):
            fl.write(json.dumps(r) + "\n")
            fl.flush()
            if "error" in r:
                n_err += 1
                print(f"ERROR {r['run']}\n{r['error']}", flush=True)
            else:
                kept = 100 * sum(r["kept"]) / max(sum(r["labelled"]), 1)
                print(f"{r['run']}: {r['images']} images, {r['unfit']} unfit, {r['failed_quality']} failed the quality "
                      f"filter, {kept:.1f} % of labelled pixels kept, {r['seconds']} s", flush=True)
    print(f"done, {n_err} errors", flush=True)


if __name__ == "__main__":
    main()
