"""Lifter correctness on synthetic scenes (G-05b plan Step 3 (a)-(c); GPU integration script, not a unit test).

(a) Linearity: with <= 31 Gaussians and identity colours the render gives each Gaussian's blending weight w_i(p);
    the back-projected histogram must equal sum_p w_i(p) Y_c(p) within 1e-4 (relative to its largest entry).
(b) Occlusion against an independent reference: a pure-torch renderer of gsplat's eval3d rule
    (``gsplat/cuda/csrc/RasterizeToPixelsFromWorld3DGS.cuh`` process_fetch_round_blend; constants in
    ``cuda/include/Common.h``): response at the ray's closest approach in the Gaussian's normalised frame, skipped if
    that point is behind the ray origin (hit_t < 0), alpha = min(0.99, opacity x exp(-0.5 d^2)), skipped below 1/255,
    front-to-back in distance order, and a Gaussian that would bring T to <= 1e-4 is not accumulated and ends the
    pixel. Same (j + 0.5) rays as the lifter. Front Gaussian 0.99 opacity, isotropic 0.5 m at 10 m; back Gaussian on
    the same ray at 12 m, opacity 0.9, isotropic 0.5 m and 0.05 m. The lifter's back / front weight ratio must equal
    the reference's within 1e-3 relative.
(c) Dynamic: one Gaussian with 3 knots 0.5 s apart and falloff crosses a label boundary between two timestamps; the
    class split of its histogram must equal the reference weights at the analytically interpolated positions and
    falloff opacities within 1e-3 relative.

    python tools/gfm/check_lift.py        # exits 0 iff (a)-(c) pass
"""

from __future__ import annotations

import math
import sys

from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from instant_nurec.primitives.kelvin_primitive import KelvinDynamicLayer
from tools.gfm.lift import (
    ANY_CHANNEL,
    NO_LABEL,
    GaussianSet,
    LiftCamera,
    LiftImage,
    Rasterizer,
    lift_histograms,
    lift_image,
)


ALPHA_THRESHOLD = 1.0 / 255.0
MAX_ALPHA = 0.99
TRANSMITTANCE_THRESHOLD = 1e-4


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """wxyz unit quaternions (N, 4) -> rotation matrices (N, 3, 3)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(-1, 3, 3)


def reference_weights(g: GaussianSet, rays: torch.Tensor) -> torch.Tensor:
    """Pure-torch eval3d blending weights (N, H, W) in float64 for a handful of Gaussians."""
    o, d = rays[..., :3].double(), rays[..., 3:].double()
    R = quat_to_rotmat(g.quats.double())
    iscl_rot = R.transpose(1, 2) / g.scales.double()[:, :, None]  # diag(1 / s) R^T
    gro = torch.einsum("nij,nhwj->nhwi", iscl_rot, o[None] - g.positions.double()[:, None, None])
    grd = torch.nn.functional.normalize(torch.einsum("nij,hwj->nhwi", iscl_rot, d), dim=-1)
    hit_t = -(grd * gro).sum(-1)
    gray = torch.linalg.cross(grd, gro).pow(2).sum(-1)
    alpha = torch.clamp(g.opacities.double()[:, None, None] * torch.exp(-0.5 * gray), max=MAX_ALPHA)
    valid = (hit_t >= 0) & (alpha >= ALPHA_THRESHOLD)
    # distance order: the hit distance (scale * grd * hit_t) per pixel
    hit = (g.scales.double()[:, None, None] * grd * hit_t[..., None]).norm(dim=-1)
    order = torch.argsort(torch.where(valid, hit, torch.inf), dim=0)
    weights = torch.zeros_like(alpha)
    T = torch.ones(alpha.shape[1:], dtype=torch.float64, device=alpha.device)
    done = torch.zeros_like(T, dtype=torch.bool)
    for k in range(len(g)):
        i = order[k]
        a = alpha.gather(0, i[None])[0]
        v = valid.gather(0, i[None])[0] & ~done
        next_T = T * (1 - a)
        stop = v & (next_T <= TRANSMITTANCE_THRESHOLD)
        acc = v & ~stop
        w = torch.where(acc, a * T, 0.0)
        weights.scatter_add_(0, i[None], w[None])
        T = torch.where(acc, next_T, T)
        done |= stop
    return weights


def _camera(w=160, h=120, f=140.0, t_us=0) -> LiftCamera:
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)
    return LiftCamera(c2w=np.eye(4), K=K, wh=(w, h), t_us=t_us, name="synthetic")


def _isotropic(positions, sizes, opacities, device) -> GaussianSet:
    n = len(positions)
    q = torch.zeros(n, 4, device=device)
    q[:, 0] = 1.0
    return GaussianSet(positions=torch.tensor(positions, dtype=torch.float32, device=device), quats=q,
                       scales=torch.tensor(sizes, dtype=torch.float32, device=device)[:, None].expand(n, 3).contiguous(),
                       opacities=torch.tensor(opacities, dtype=torch.float32, device=device))


def check_linearity(rasterizer: Rasterizer, device) -> tuple[bool, str]:
    rng = np.random.default_rng(0)
    n, n_classes = 24, 6
    cam = _camera()
    pos = np.c_[rng.uniform(-3, 3, n), rng.uniform(-2, 2, n), rng.uniform(6, 14, n)]
    quats = torch.nn.functional.normalize(torch.tensor(rng.normal(size=(n, 4)), dtype=torch.float32), dim=-1)
    g = GaussianSet(positions=torch.tensor(pos, dtype=torch.float32, device=device), quats=quats.to(device),
                    scales=torch.tensor(rng.uniform(0.1, 0.8, (n, 3)), dtype=torch.float32, device=device),
                    opacities=torch.tensor(rng.uniform(0.2, 0.95, n), dtype=torch.float32, device=device))
    w, h = cam.wh
    labels = rng.integers(0, n_classes, (h, w)).astype(np.uint8)
    labels[rng.random((h, w)) < 0.2] = NO_LABEL
    ego = np.zeros((h, w), bool)
    ego[-15:] = True
    image = LiftImage(camera=cam, labels=labels, ego=ego, area_scale=2.5)
    H = lift_image(rasterizer, g, image, n_classes).double()
    eye = torch.zeros(n, 32, device=device)
    eye[torch.arange(n), torch.arange(n)] = 1.0
    with torch.no_grad():
        out, _ = rasterizer(g, eye, cam)
    W = out[..., :n].double().permute(2, 0, 1)  # (n, H, W) blending weights
    lab = torch.as_tensor(labels, device=device).long()
    valid = ~torch.as_tensor(ego, device=device)
    ref = torch.zeros(n, 32, dtype=torch.float64, device=device)
    for c in range(n_classes):
        ref[:, c] = (W * ((lab == c) & valid)).sum((1, 2)) * 2.5
    ref[:, ANY_CHANNEL] = (W * valid).sum((1, 2)) * 2.5
    err = float((H - ref).abs().max() / ref.abs().max())
    seen = int((ref[:, ANY_CHANNEL] > 0).sum())
    return err <= 1e-4, f"(a) linearity: max |H - sum_p w Y| / max|H| = {err:.2e} (<= 1e-4), {seen}/{n} Gaussians seen"


def check_occlusion(rasterizer: Rasterizer, device) -> tuple[bool, str]:
    cam = _camera(w=192, h=192, f=160.0)
    cam.K[0, 2] = cam.K[1, 2] = 96.0
    rays = cam.rays(device)
    lines, ok = [], True
    for back_size in (0.5, 0.05):
        g = _isotropic([[0, 0, 10], [0, 0, 12]], [0.5, back_size], [0.99, 0.9], device)
        image = LiftImage(camera=cam, labels=np.zeros((192, 192), np.uint8))
        H = lift_image(rasterizer, g, image, 1)[:, ANY_CHANNEL].double()
        ref = reference_weights(g, rays).sum((1, 2))
        r_lift, r_ref = float(H[1] / H[0]), float(ref[1] / ref[0])
        rel = abs(r_lift / r_ref - 1)
        ok &= rel <= 1e-3
        lines.append(f"(b) occlusion, back {back_size} m: back/front lifter {r_lift:.6f} vs reference {r_ref:.6f} "
                     f"(rel {rel:.2e} <= 1e-3); front weight lifter {float(H[0]):.3f} vs reference {float(ref[0]):.3f}")
    return ok, "\n".join(lines)


def check_dynamic(rasterizer: Rasterizer, device) -> tuple[bool, str]:
    cam_w, cam_h = 160, 120
    k_t = torch.tensor([[1_000_000, 1_500_000, 2_000_000]], device=device)
    knots = torch.tensor([[[-1.5, 0.0, 10.0], [0.0, 0.0, 10.0], [1.5, 0.0, 10.0]]], device=device)
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
    s = torch.full((1, 3), 0.25, device=device)
    layer = KelvinDynamicLayer(rotations=q, scales=s, rgb=torch.zeros(1, 3, device=device),
                               max_densities=torch.tensor([[0.8]], device=device), keyframe_positions=knots,
                               keyframe_timestamps_us=k_t, falloff=True)
    labels = np.zeros((cam_h, cam_w), np.uint8)
    labels[:, cam_w // 2:] = 1  # class 0 left of the centre column, class 1 right
    times = (900_000, 1_900_000)  # before the first knot (fading in), late in the last segment (fading out)
    images = [LiftImage(camera=_camera(cam_w, cam_h, t_us=t), labels=labels) for t in times]
    empty = GaussianSet(
        positions=torch.zeros(0, 3, device=device), quats=torch.zeros(0, 4, device=device),
        scales=torch.zeros(0, 3, device=device), opacities=torch.zeros(0, device=device))
    _, H_dyn, _ = lift_histograms(empty, layer, images, 2, rasterizer)
    H_dyn = H_dyn[0].double()

    def analytic(t: int) -> tuple[list[float], float]:
        """Position by linear interpolation (extrapolation before the first knot, as the layer clamps the segment
        index), density by the falloff formula of ``KelvinDynamicLayer`` (exponent 10)."""
        tk = [1.0e6, 1.5e6, 2.0e6]
        seg = 0 if t < tk[1] else 1
        a = (t - tk[seg]) / (tk[seg + 1] - tk[seg])
        x = -1.5 + 1.5 * (seg + a)
        f = 1 - math.exp(-((1 + max(a, -1.0)) ** 10)) if seg == 0 else math.exp(-(a**10))
        return [x, 0.0, 10.0], 0.8 * f

    ref = torch.zeros(2, dtype=torch.float64, device=device)
    split = []
    for t, image in zip(times, images):
        pos, dens = analytic(t)
        g = _isotropic([pos], [0.25], [dens], device)
        w = reference_weights(g, image.camera.rays(device))[0]
        lab = torch.as_tensor(labels, device=device).long()
        for c in (0, 1):
            ref[c] += (w * (lab == c)).sum()
        split.append(f"t={t}: x={pos[0]:+.3f} m, opacity {dens:.4f}")
    rel = float(((H_dyn[:2] - ref).abs() / ref.abs().clamp_min(1e-12)).max())
    ok = rel <= 1e-3 and bool((ref > 0).all())
    return ok, (f"(c) dynamic: lifter class split {H_dyn[0]:.4f} / {H_dyn[1]:.4f} vs reference {ref[0]:.4f} / "
                f"{ref[1]:.4f} (max rel {rel:.2e} <= 1e-3); " + "; ".join(split))


def main() -> int:
    device = torch.device("cuda")
    rasterizer = Rasterizer()
    results = [check(rasterizer, device) for check in (check_linearity, check_occlusion, check_dynamic)]
    for ok, msg in results:
        print(("PASS " if ok else "FAIL ") + msg)
    return 0 if all(ok for ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
