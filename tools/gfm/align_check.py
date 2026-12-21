"""Image alignment of the lifting cameras, with positive controls (G-05b plan Step 4).

Per lifting image (a context frame at native resolution): render RGB from its window's Gaussians (static + dynamic at
the frame's time, the window's per-camera ISP affine) and compare it with the source image shifted by every integer
(dy, dx) in [-5, 5]^2, in a 3 x 3 grid of regions (a focal error is radial: zero at the centre, largest at the
edges). Score = normalised cross-correlation of Sobel edge magnitudes on foreground pixels (alpha > 0.9, ego
excluded; regions with < 30 % foreground skipped); the peak is refined to sub-pixel by a 3-point quadratic per axis.

Unit = camera, as in the plan: per (scene, camera) and region, the median peak over all its lifting images; region
offset = max(|median dy|, |median dx|). A camera passes iff the median of its region offsets <= ``--tol-px`` (the worst
region is reported). User decisions 2026-12-04, from measurements: tolerance 2.5 px (the plan's literal rule, nearest
integer shift = 0, i.e. 0.5 px, failed every camera on a systematic ~1-2 px offset, ~0.5 px of the 504 x 280 input);
median over regions, not the worst region (on the 12 dev + eval-10 scenes the worst region failed 9 scenes on 29 of
642 regions, mostly texture-poor top corners, several at the search edge; the median is <= 1.81 px on all 72 cameras
while the scene-0002 controls give >= 3.31 px (3 px shift) and >= 2.69 px (1 % focal)). Why per image integer argmax is not used (measured 2026-12-03): B0's
Gaussians come from 504 x 280 context pixels (~3.2 native px), so native PSNR over +-4 px varies by 0.3-1.6 dB and the
per-image argmax scatters to the search edge; all 60 tested scene-0002 images were flagged as exported.

Controls (``--controls``): the source image shifted by 3 px, and the render's focal length scaled by 1.01; each must
flag every camera. Scenes: < 5 % of cameras may fail (failing cameras listed and excluded); otherwise the scene stops.

    python tools/gfm/align_check.py --scenes tools/gfm/scenes/eval10.txt [--controls] [--every 2] [--tol-px 2.5] [--rejudge]
"""

from __future__ import annotations

import sys

from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script from the repo root

from tools.gfm import gsplat_env  # noqa: F401  (gsplat JIT settings: must run before gsplat is imported)


# isort: split

import argparse
import copy
import json

import cv2
import numpy as np
import torch

from tools.gfm import cameras as C
from tools.gfm.common import REPO, chunk_plys, read_scenes
from tools.gfm.lift import GaussianSet, Rasterizer, dynamic_at, load_dynamic, load_ply


MAX_SHIFT = 5
GRID = 3
MIN_FG = 0.3
TOL_PX = 2.5  # user decision 2026-12-04 (the plan's literal 0.5 px failed every camera; see docstring)
FAIL_SHARE = 0.05


def render_rgb(rast: Rasterizer, static: GaussianSet, dynamic, camera, affine: np.ndarray, device):
    g = static
    if dynamic is not None:
        d = dynamic_at(dynamic, camera.t_us)
        g = GaussianSet(*(torch.cat([a, b]) for a, b in zip(
            (static.positions, static.quats, static.scales, static.opacities),
            (d.positions, d.quats, d.scales, d.opacities))), rgb=torch.cat([static.rgb, dynamic.rgb]))
    with torch.no_grad():
        out, alpha = rast(g, g.rgb, camera)
    A = torch.as_tensor(affine, dtype=torch.float32, device=device)
    rgb = out[..., :3] @ A[:, :3].T + A[:, 3] * alpha  # ISP affine on the foreground (sky composite not needed)
    return rgb.clamp(0, 1), alpha[..., 0]


def sobel(rgb: torch.Tensor) -> torch.Tensor:
    g = rgb.mean(-1)[None, None]
    k = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=rgb.device)[None, None]
    gx, gy = torch.nn.functional.conv2d(g, k, padding=1), torch.nn.functional.conv2d(g, k.transpose(-1, -2), padding=1)
    return torch.sqrt(gx**2 + gy**2)[0, 0]


def refine(score: np.ndarray) -> tuple[float, float]:
    """Sub-pixel (dy, dx) of the maximum of a (2S+1, 2S+1) score: argmax + 3-point quadratic per axis."""
    s = MAX_SHIFT
    i, j = np.unravel_index(np.nanargmax(score), score.shape)

    def q(a, b, c):
        d = a - 2 * b + c
        return 0.0 if d >= 0 else 0.5 * (a - c) / d

    dy = i - s + (q(score[i - 1, j], score[i, j], score[i + 1, j]) if 0 < i < 2 * s else 0.0)
    dx = j - s + (q(score[i, j - 1], score[i, j], score[i, j + 1]) if 0 < j < 2 * s else 0.0)
    return float(dy), float(dx)


def _region_sums(x: torch.Tensor, ys: np.ndarray, xs: np.ndarray) -> torch.Tensor:
    """(GRID, GRID) sums of x over the regions [ys[a]:ys[a+1], xs[b]:xs[b+1]] via an integral image."""
    c = torch.nn.functional.pad(x.double().cumsum(0).cumsum(1), (1, 0, 1, 0))
    yi, xi = torch.as_tensor(ys, device=x.device), torch.as_tensor(xs, device=x.device)
    return c[yi[1:, None], xi[None, 1:]] - c[yi[:-1, None], xi[None, 1:]] - c[yi[1:, None], xi[None, :-1]] \
        + c[yi[:-1, None], xi[None, :-1]]


def region_peaks(render: torch.Tensor, image: torch.Tensor, valid: torch.Tensor) -> dict:
    """{(a, b): (dy, dx)}: sub-pixel peak of the edge NCC per region with enough foreground.
    NCC(dy, dx) = sum(e1m * e2) / sqrt(sum(e1m^2) * (sum(v e2^2) - sum(v e2)^2 / sum(v))), with e1m the render's
    mean-removed edge map on the region's valid pixels (so sum(e1m) = 0) and e2 the shifted image's edge map."""
    s = MAX_SHIFT
    er, ei = sobel(render), sobel(image)
    h, w = valid.shape
    ys, xs = np.linspace(s, h - s, GRID + 1).astype(int), np.linspace(s, w - s, GRID + 1).astype(int)
    crop = (slice(s, h - s), slice(s, w - s))
    yc, xc = ys - s, xs - s
    v, e1 = valid[crop].double(), er[crop].double()
    n = _region_sums(v, yc, xc)
    mean1 = _region_sums(e1 * v, yc, xc) / n.clamp_min(1)
    # per-pixel region mean of e1: expand the (GRID, GRID) means onto the region grid
    ry = torch.bucketize(torch.arange(h - 2 * s, device=v.device), torch.as_tensor(yc[1:-1], device=v.device), right=True)
    rx = torch.bucketize(torch.arange(w - 2 * s, device=v.device), torch.as_tensor(xc[1:-1], device=v.device), right=True)
    e1m = (e1 - mean1[ry[:, None], rx[None, :]]) * v
    s11 = _region_sums(e1m**2, yc, xc)
    score = torch.empty(2 * s + 1, 2 * s + 1, GRID, GRID, dtype=torch.float64, device=v.device)
    for i, dy in enumerate(range(-s, s + 1)):
        for j, dx in enumerate(range(-s, s + 1)):
            e2 = ei[s + dy:h - s + dy, s + dx:w - s + dx].double()
            s12 = _region_sums(e1m * e2, yc, xc)
            s2 = _region_sums(v * e2, yc, xc)
            s22 = _region_sums(v * e2**2, yc, xc) - s2**2 / n.clamp_min(1)
            score[i, j] = s12 / torch.sqrt((s11 * s22).clamp_min(1e-24))
    score = score.cpu().numpy()
    frac = (n / torch.as_tensor(np.diff(yc)[:, None] * np.diff(xc)[None, :], device=n.device)).cpu().numpy()
    return {(a, b): refine(score[:, :, a, b]) for a in range(GRID) for b in range(GRID) if frac[a, b] >= MIN_FG}


def check_scene(scene: str, export_dir: Path, device, every: int, control: str | None, tol: float) -> dict:
    index = C.load_index(scene)
    ego = {}
    rast = Rasterizer()
    peaks: dict[str, list] = {}
    for ply in chunk_plys(export_dir, scene):
        static = load_ply(ply, device)
        dynamic = load_dynamic(ply.with_suffix(".dynamic.npz"), device)
        cams = np.load(ply.with_suffix(".cameras.npz"))
        sky = np.load(ply.with_suffix(".sky.npz"))
        affine = {str(n): a for n, a in zip(sky["affine_sensor_ids"], sky["affine_matrix"])}
        for k, (cam, t) in enumerate(zip(cams["camera"].astype(str), cams["timestamps_us"])):
            if k % every:
                continue
            camera = C.native_camera(index, cam, int(t))
            if control == "focal":
                camera = copy.copy(camera)
                camera.K = camera.K.copy()
                camera.K[0, 0] *= 1.01
                camera.K[1, 1] *= 1.01
            frame = next(f for f in index["frames"][cam] if int(f["t_us"]) == int(t))
            img = cv2.cvtColor(cv2.imread(frame["img"]), cv2.COLOR_BGR2RGB)
            if control == "shift":
                img = np.roll(img, 3, axis=1)
            if cam not in ego:
                ego[cam] = torch.as_tensor(C.native_ego_mask(index, cam), device=device)
            image = torch.as_tensor(img, device=device).float() / 255
            with torch.no_grad():
                rgb, alpha = render_rgb(rast, static, dynamic, camera, affine[cam], device)
            valid = ((alpha > 0.9) & ~ego[cam]).float()
            peaks.setdefault(cam, []).append(region_peaks(rgb, image, valid))
        del static, dynamic
        torch.cuda.empty_cache()
    cameras = {}
    for cam, per_image in peaks.items():
        regions = {}
        for a in range(GRID):
            for b in range(GRID):
                pk = np.array([p[(a, b)] for p in per_image if (a, b) in p])
                if len(pk):
                    regions[f"{a}{b}"] = {"n": len(pk), "median_dy": float(np.median(pk[:, 0])),
                                          "median_dx": float(np.median(pk[:, 1]))}
        cameras[cam] = {"n_images": len(per_image), "regions": regions}
    return judge({"scene": scene, "control": control, "cameras": cameras}, tol)


def judge(result: dict, tol: float) -> dict:
    """Per-camera pass / fail from the region medians (see the module docstring); fills the summary fields."""
    for v in result["cameras"].values():
        offsets = [max(abs(r["median_dy"]), abs(r["median_dx"])) for r in v["regions"].values()]
        v["worst_px"] = max(offsets, default=float("nan"))
        v["median_region_px"] = float(np.median(offsets)) if offsets else float("nan")
        v["pass"] = bool(offsets) and v["median_region_px"] <= tol
    n_fail = sum(not c["pass"] for c in result["cameras"].values())
    return {**result, "tol_px": tol, "statistic": "median over regions of max(|median dy|, |median dx|)",
            "n_cameras": len(result["cameras"]), "n_fail": n_fail, "fail_share": n_fail / max(len(result["cameras"]), 1),
            "failing": sorted(c for c, v in result["cameras"].items() if not v["pass"])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", required=True)
    parser.add_argument("--export-dir", type=Path, default=REPO / "outputs/gfm/b0_export")
    parser.add_argument("--out-dir", type=Path, default=REPO / "outputs/gfm/align")
    parser.add_argument("--controls", action="store_true", help="also run the shift and focal controls")
    parser.add_argument("--every", type=int, default=1, help="test every k-th context frame")
    parser.add_argument("--tol-px", type=float, default=TOL_PX, help="max median region offset per camera, native px")
    parser.add_argument("--rejudge", action="store_true", help="re-evaluate the saved JSONs (no rendering)")
    args = parser.parse_args()
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rc = 0
    for scene in read_scenes(args.scenes):
        for control in ([None, "shift", "focal"] if args.controls else [None]):
            name = f"{scene}{'' if control is None else '_' + control}.json"
            if args.rejudge:
                r = judge(json.loads((args.out_dir / name).read_text()), args.tol_px)
            else:
                r = check_scene(scene, args.export_dir, device, args.every, control, args.tol_px)
            (args.out_dir / name).write_text(json.dumps(r, indent=1))
            if control is None:
                ok = r["fail_share"] < FAIL_SHARE
            else:
                ok = r["n_fail"] == r["n_cameras"]  # the control must flag every camera
            rc |= not ok
            med = {c: round(v["median_region_px"], 2) for c, v in r["cameras"].items()}
            worst = max(v["worst_px"] for v in r["cameras"].values())
            print(f"{'PASS' if ok else 'FAIL'} {scene} {control or 'as exported'}: {r['n_fail']}/{r['n_cameras']} "
                  f"cameras flagged at tol {args.tol_px} px; median region offset per camera {med}; worst region "
                  f"{worst:.2f} px", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
