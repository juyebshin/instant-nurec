"""Gradient back-projection of 2D class labels onto Gaussians (G-05b plan Steps 2-3; arXiv 2411.15193).

Per image: give every Gaussian a zero class vector, render it with the training renderer (gsplat 3DGUT, eval3d,
calibrated world rays), take L = sum_p R(p) . Y(p) with Y the one-hot label image, and backpropagate once. The
gradient on Gaussian i's colour channel c is sum_p w_i(p) Y_c(p), with w_i(p) = alpha_i(p) T_i(p) its blending weight:
the contribution-weighted class histogram. Dynamic Gaussians take part at the image's timestamp.

Channel layout of a histogram H (N, 32): channels 0..C-1 = the class list's classes; channel 31 = every non-ego pixel
(labelled or not), so ``labelled_frac = weight / H[:, 31]``. Y carries the factor (native width / render width)^2, so
weights are in native-pixel area at any render resolution and ``tau_w`` keeps its meaning.
"""

from __future__ import annotations

from tools.gfm import gsplat_env  # noqa: F401  (gsplat JIT settings: must run before gsplat is imported)


# isort: split

import time

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from instant_nurec.predict.render_preview import _reference_renderer_config, _reference_ut_parameters, require_gsplat
from instant_nurec.primitives.kelvin_primitive import KelvinDynamicLayer
from instant_nurec.utils.gaussians.utils import C0
from tools.gfm.hist import ANY_CHANNEL, N_CHANNELS, NO_LABEL, TAU_W, readouts  # noqa: F401  (re-exported)


@dataclass
class GaussianSet:
    """Static Gaussians: positions (N, 3), unit quaternions wxyz (N, 4), linear scales (N, 3), opacities (N,)."""

    positions: torch.Tensor
    quats: torch.Tensor
    scales: torch.Tensor
    opacities: torch.Tensor
    rgb: torch.Tensor | None = None
    semantic: torch.Tensor | None = None
    normals: torch.Tensor | None = None

    def __len__(self) -> int:
        return len(self.positions)

    def subset(self, keep: torch.Tensor) -> GaussianSet:
        return GaussianSet(*(None if v is None else v[keep] for v in (
            self.positions, self.quats, self.scales, self.opacities, self.rgb, self.semantic, self.normals)))


@dataclass
class LiftCamera:
    """Pinhole camera: OpenCV camera-to-world ``c2w`` (4, 4), ``K`` (3, 3) and ``wh`` of the grid rendered at."""

    c2w: np.ndarray
    K: np.ndarray
    wh: tuple[int, int]
    t_us: int
    name: str = ""

    def rays(self, device: torch.device) -> torch.Tensor:
        """World rays (H, W, 6) = origin, unit direction; pixel centres at j + 0.5, principal point as given
        (the ncore pinhole convention, as the model's renderer and ``tools/viewer.py`` use)."""
        w, h = self.wh
        K = torch.as_tensor(self.K, dtype=torch.float64, device=device)
        c2w = torch.as_tensor(self.c2w, dtype=torch.float64, device=device)
        v, u = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float64) + 0.5,
                              torch.arange(w, device=device, dtype=torch.float64) + 0.5, indexing="ij")
        d = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
        d = torch.nn.functional.normalize(d @ c2w[:3, :3].T, dim=-1)
        return torch.cat([c2w[:3, 3].expand(h, w, 3), d], -1).float().contiguous()


@dataclass
class LiftImage:
    camera: LiftCamera
    labels: np.ndarray  # (H, W) uint8 class index (< n_classes) or NO_LABEL, on the camera's grid
    ego: np.ndarray | None = None  # (H, W) bool, True = ego pixel (excluded everywhere)
    area_scale: float = 1.0  # (native width / render width)^2


def load_ply(path: Path, device: torch.device) -> GaussianSet:
    """An exported PLY (``predict/export_ply.py``) -> GaussianSet, in file order."""
    import point_cloud_utils as pcu

    mesh = pcu.load_triangle_mesh(str(path))
    a = mesh.vertex_data.custom_attributes
    t = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=device)
    normals = mesh.vertex_data.normals
    return GaussianSet(
        positions=t(mesh.vertex_data.positions).float(),
        quats=torch.nn.functional.normalize(t(np.stack([a[f"rot_{i}"] for i in range(4)], -1)).float(), dim=-1),
        scales=t(np.stack([a[f"scale_{i}"] for i in range(3)], -1)).float().exp(),
        opacities=torch.sigmoid(t(a["opacity"]).float()),
        rgb=t(np.stack([a[f"f_dc_{i}"] for i in range(3)], -1)).float() * C0 + 0.5,
        semantic=t(a["semantic_class"]).long() if "semantic_class" in a else None,
        normals=None if normals is None or len(normals) == 0 else t(normals).float(),
    )


def load_dynamic(path: Path, device: torch.device) -> KelvinDynamicLayer | None:
    """An exported ``.dynamic.npz`` (layer 0) -> KelvinDynamicLayer, in file order; None if empty."""
    if not path.exists():
        return None
    dyn = np.load(path)
    if int(dyn["n_layers"]) == 0 or len(dyn["layer_0_max_densities"]) == 0:
        return None
    t = lambda x: torch.as_tensor(x, device=device)
    bounds = dyn.get("layer_0_motion_time_bounds_us")
    return KelvinDynamicLayer(
        rotations=t(dyn["layer_0_rotations"]).float(),
        scales=t(dyn["layer_0_scales"]).float(),
        rgb=t(dyn["layer_0_rgb"]).float(),
        max_densities=t(dyn["layer_0_max_densities"]).float(),
        keyframe_positions=t(dyn["layer_0_keyframe_positions"]).float(),
        keyframe_timestamps_us=t(dyn["layer_0_keyframe_timestamps_us"]).long(),
        falloff=bool(dyn["layer_0_falloff"]),
        motion_time_bounds_us=None if bounds is None else t(bounds).long(),
    )


def dynamic_at(dynamic: KelvinDynamicLayer, t_us: int) -> GaussianSet:
    """The dynamic layer at ``t_us`` (interpolated positions, falloff applied to opacity), in layer order."""
    layer = dynamic.interpolate(int(t_us))
    return GaussianSet(positions=layer.positions.float(), quats=torch.nn.functional.normalize(
        layer.rotations.float(), dim=-1), scales=layer.scales.float(), opacities=layer.densities[:, 0].float())


class Rasterizer:
    """gsplat 3DGUT with the training renderer's settings (``training/renderer.py``), ParallelBatch with the
    MixedBatch fallback for tiles over ParallelBatch's per-tile batch cap."""

    def __init__(self):
        from gsplat.rendering import RendererConfig_MixedBatch

        self.rasterization = require_gsplat()
        self.parallel_batch, self.mixed_batch = _reference_renderer_config(), RendererConfig_MixedBatch()
        self.ut_params = _reference_ut_parameters()
        self.n_mixed_fallbacks = 0

    def __call__(self, g: GaussianSet, colors: torch.Tensor, camera: LiftCamera, render_mode: str = "RGB"):
        device = g.positions.device
        w, h = camera.wh
        rays = camera.rays(device)
        c2w = torch.as_tensor(camera.c2w, dtype=torch.float32, device=device)
        K = torch.as_tensor(camera.K, dtype=torch.float32, device=device)

        def raster(config):
            return self.rasterization(
                means=g.positions[None], quats=g.quats[None], scales=g.scales[None], opacities=g.opacities[None],
                colors=colors[None], viewmats=torch.linalg.inv(c2w)[None, None], Ks=K[None, None],
                width=w, height=h, near_plane=0.2, far_plane=torch.finfo(torch.float32).max, radius_clip=0.0,
                eps2d=0.5477225575051661**2, sh_degree=None, tile_size=None, render_mode=render_mode, packed=False,
                sparse_grad=False, absgrad=False, with_ut=True, ut_params=self.ut_params, renderer_config=config,
                with_eval3d=True, global_z_order=False, rays=rays[None], camera_model="pinhole",
            )

        try:
            out, alpha, _ = raster(self.parallel_batch)
        except RuntimeError as e:
            if "max batches per tile" not in str(e):
                raise
            self.n_mixed_fallbacks += 1
            out, alpha, _ = raster(self.mixed_batch)
        return out[0, 0], alpha[0, 0]


def label_targets(image: LiftImage, n_classes: int, device: torch.device) -> torch.Tensor:
    """Y (H, W, 32): one-hot class x area scale, zero on ego and unlabelled pixels; channel 31 = scale on every
    non-ego pixel."""
    if n_classes > ANY_CHANNEL:
        raise ValueError(f"{n_classes} classes do not fit in channels 0..{ANY_CHANNEL - 1}")
    w, h = image.camera.wh
    labels = torch.as_tensor(np.asarray(image.labels), device=device).long()
    if labels.shape != (h, w):
        raise ValueError(f"labels {tuple(labels.shape)} != camera grid {(h, w)}")
    bad = (labels >= n_classes) & (labels != NO_LABEL)
    if bad.any():
        raise ValueError(f"label values {labels[bad].unique().tolist()} outside 0..{n_classes - 1} and {NO_LABEL}")
    valid = torch.ones(h, w, dtype=torch.bool, device=device)
    if image.ego is not None:
        valid &= ~torch.as_tensor(np.asarray(image.ego), device=device, dtype=torch.bool)
    Y = torch.zeros(h * w, N_CHANNELS, device=device)
    valid, labels = valid.reshape(-1), labels.reshape(-1)
    labelled = torch.nonzero(valid & (labels != NO_LABEL))[:, 0]
    Y[labelled, labels[labelled]] = image.area_scale
    Y[valid, ANY_CHANNEL] = image.area_scale
    return Y.reshape(h, w, N_CHANNELS)


NEAR = 0.2  # Rasterizer near_plane: gsplat drops Gaussians whose centre depth is below it


def in_frustum(g: GaussianSet, camera: LiftCamera, n_sigma: float = 3.5) -> torch.Tensor:
    """Conservative frustum test: False only for Gaussians that cannot touch any pixel ray of the image.

    gsplat drops centres at depth <= NEAR. Otherwise a Gaussian is kept iff its centre lies within R = n_sigma x its
    largest scale of each of the four side planes of the pixel-ray cone (u in [0, w], v in [0, h]): the distance from
    a point to a convex cone is at least its distance to any violated side plane, and eval3d's alpha >= 1/255 needs
    a whitened ray distance <= sqrt(2 ln(255 x 0.99)) = 3.33, i.e. a Euclidean distance <= 3.33 x the largest scale."""
    c2w = torch.as_tensor(camera.c2w, dtype=torch.float32, device=g.positions.device)
    x, y, z = ((g.positions - c2w[:3, 3]) @ c2w[:3, :3]).unbind(-1)
    R = n_sigma * g.scales.max(-1).values
    (fx, _, cx), (_, fy, cy) = camera.K[0], camera.K[1]
    w, h = camera.wh
    keep = z > NEAR
    # inside half-space of each side plane: f * x - (u0 - c) * z >= 0 (left / top), <= 0 (right / bottom)
    for f, c, coord, lo, hi in ((fx, cx, x, 0.0, float(w)), (fy, cy, y, 0.0, float(h))):
        keep &= (f * coord - (lo - c) * z) / float(np.hypot(f, lo - c)) >= -R
        keep &= ((hi - c) * z - f * coord) / float(np.hypot(f, hi - c)) >= -R
    return keep


def _visible(g: GaussianSet, camera: LiftCamera, cull: bool) -> torch.Tensor:
    """Indices of the Gaussians that take part in a render: finite, opacity > 0 and (``cull``) in the frustum."""
    keep = torch.isfinite(g.positions).all(-1) & (g.opacities > 0)
    if cull:
        keep &= in_frustum(g, camera)
    return torch.nonzero(keep)[:, 0]


def _render_grad(rasterizer: Rasterizer, sub: GaussianSet, image: LiftImage, n_classes: int) -> torch.Tensor:
    """(len(sub), 32): the gradient of sum(R * Y) w.r.t. zero colours of the Gaussians rendered."""
    colors = torch.zeros(len(sub), N_CHANNELS, device=sub.positions.device, requires_grad=True)
    Y = label_targets(image, n_classes, sub.positions.device)
    with torch.enable_grad():
        rendered, _ = rasterizer(sub, colors, image.camera, render_mode="RGB")
        (rendered * Y).sum().backward()
    return colors.grad


def lift_image(rasterizer: Rasterizer, g: GaussianSet, image: LiftImage, n_classes: int, cull: bool = True,
               out: torch.Tensor | None = None) -> torch.Tensor:
    """(N, 32) histogram contribution of one image, added into ``out`` if given. Gaussians with non-finite positions,
    zero opacity or (``cull``) no possible footprint in the image are left out of the render and get zero rows
    (culling changes renders only at the level of the renderer's own depth-sort tie order: two identical renders
    already differ by ~1e-3). The image is always rendered whole: 3DGUT rejects Gaussians whose sigma points leave
    the image + margin, so a crop would not reproduce the full render at its borders."""
    out = torch.zeros(len(g), N_CHANNELS, device=g.positions.device) if out is None else out
    idx = _visible(g, image.camera, cull)
    if len(idx):
        grad = _render_grad(rasterizer, g.subset(idx), image, n_classes)
        out.index_add_(0, idx.to(out.device), grad.to(out.device))
    return out


def lift_histograms(static: GaussianSet, dynamic: KelvinDynamicLayer | None, images: list[LiftImage],
                    n_classes: int, rasterizer: Rasterizer | None = None, log=None, hist_device=None
                    ) -> tuple[torch.Tensor, torch.Tensor | None, dict]:
    """Accumulate the histograms of ``images`` on the static set and (at each image's timestamp) the dynamic layer.
    Per image only the visible static and dynamic Gaussians are gathered and rendered together (static first).
    ``hist_device`` (default: the Gaussians' device) holds the histograms, e.g. "cpu" for a whole-log set.
    Returns H_static (Ns, 32), H_dynamic (Nd, 32) or None, and run statistics (s/image, peak memory)."""
    rasterizer = rasterizer or Rasterizer()
    device = static.positions.device
    n_static = len(static)
    n_dyn = 0 if dynamic is None else len(dynamic)
    H = torch.zeros(n_static + n_dyn, N_CHANNELS, device=hist_device or device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    fields = ("positions", "quats", "scales", "opacities")
    for k, image in enumerate(images):
        idx = _visible(static, image.camera, True)
        parts, rows = [static.subset(idx)], [idx]
        if n_dyn:
            d = dynamic_at(dynamic, image.camera.t_us)
            idd = _visible(d, image.camera, True)
            parts.append(d.subset(idd))
            rows.append(idd + n_static)
        rows = torch.cat(rows)
        if len(rows):
            sub = GaussianSet(**{f: torch.cat([getattr(p, f) for p in parts]) for f in fields})
            H.index_add_(0, rows.to(H.device), _render_grad(rasterizer, sub, image, n_classes).to(H.device))
        if log is not None and (k + 1) % 50 == 0:
            log(f"  {k + 1}/{len(images)} images")
    torch.cuda.synchronize(device)
    stats = {
        "n_images": len(images),
        "s_per_image": (time.perf_counter() - t0) / max(len(images), 1),
        "peak_memory_gb": torch.cuda.max_memory_allocated(device) / 2**30,
        "n_mixed_batch_fallbacks": rasterizer.n_mixed_fallbacks,
    }
    return H[:n_static], (H[n_static:] if n_dyn else None), stats
