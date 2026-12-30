"""Sky carving (``PrimitiveMergeConfig.sky_carve``): drop static Gaussians that another chunk sees open sky through.

The merge diagnostic (``outputs/merge_diag/sky_followup_pqfront/RESULTS.md``) found the Gaussians the merged scene
draws over a chunk's own sky are copies made by other chunks, mostly the chunk that saw the object from closer, that do
not line up from where this chunk looks. Each chunk's own views say what is open sky:

- a chunk renders its own static layer into each of its context frames (every ``frame_stride``-th);
- a pixel is open sky when that render's opacity is below ``max_opacity`` over a ``window_px`` square around it and
  the chunk's unsoftened observed-sky mask (``primitive.sky_cubemap_observed``) covers the pixel's ray, so holes and
  ego pixels, which the model does not call SKY, are not open;
- every other chunk's static Gaussian (after ownership) whose centre projects onto an open-sky pixel of such a frame
  gets a vote, and Gaussians with at least ``min_votes`` votes are dropped.

Only the centre is projected, and only other chunks' frames vote: a chunk's own Gaussians line up with its own views by
construction. Dynamic layers, sky and affine are untouched.

Surface votes (``keep_surface_votes`` > 0; ``PrimitiveMergeConfig.sky_carve_keep_surface_votes``, 2026-12-22). On
00885 the carve removed real thin and silhouette structure (signal heads, a lamp, crown edges) that chunks far behind
leave out of their own render (``outputs/merge_diag/carve_damage_00885/RESULTS.md``). The same voting frames also
count, for each other chunk's Gaussian, whether their own render draws an opaque surface (opacity at least
``surface_min_opacity``) at the centre's pixel at the centre's distance (expected hit distance within ``surface_rel_tol``
of it). A Gaussian with at least ``keep_surface_votes`` such frames is kept, whatever its open-sky votes.

LiDAR support (``keep_lidar_points`` > 0; ``PrimitiveMergeConfig.sky_carve_keep_lidar_points``, 2026-12-24). The
structure the 00885 carve removes is real and in place, but far views show it at sky brightness, so no rule on what
other chunks see separates it from a ghost (``outputs/merge_diag/carve_voters_00885/RESULTS.md``). Measured returns
can: a Gaussian the open-sky votes would drop is kept when at least ``keep_lidar_points`` of the given LiDAR returns
lie within ``keep_lidar_radius_m`` of its centre.
"""

from __future__ import annotations

import logging

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from instant_nurec.primitives.kelvin_primitive import KelvinInstantNuRecPrimitive, KelvinStaticLayer
from instant_nurec.utils.batch import InstantNuRecDataBatch
from instant_nurec.utils.geometry import se3_matrix_inverse, tquat_to_se3_matrix
from instant_nurec.utils.misc import unpack_optional


logger = logging.getLogger(__name__)


def open_sky_pixels(opacity: torch.Tensor, observed: torch.Tensor, *, max_opacity: float, window_px: int) -> torch.Tensor:
    """(H, W) bool: the render's ``opacity`` (H, W) is below ``max_opacity`` on every pixel of the odd ``window_px``
    square around the pixel (pixels outside the image do not count), and ``observed`` (H, W), the observed-sky mask
    sampled along each pixel's ray, is above 0.5."""
    if window_px % 2 == 0:
        raise ValueError(f"window_px must be odd, got {window_px}")
    worst = F.max_pool2d(opacity.float()[None, None], window_px, stride=1, padding=window_px // 2)[0, 0]
    return (worst < max_opacity) & (observed > 0.5)


def open_sky_votes(
    positions: torch.Tensor,
    camera_to_frame: torch.Tensor,
    project,
    open_sky: torch.Tensor,
    min_distance: float = 0.0,
) -> torch.Tensor:
    """(n,) bool: the ``positions`` (n, 3), in the frame of the camera pose ``camera_to_frame`` (4, 4), that lie in front
    of the camera, at least ``min_distance`` from its centre, and project onto a True pixel of ``open_sky`` (H, W).
    ``project`` maps camera-frame directions (n, 3) to (pixels (n, 2), valid (n,))."""
    x, y, ok, distance = _project(positions, camera_to_frame, project, open_sky.shape)
    if min_distance > 0:
        ok &= distance >= min_distance
    hit = torch.zeros(len(ok), dtype=torch.bool, device=ok.device)
    hit[ok] = open_sky[y[ok], x[ok]]
    return hit


def surface_votes(
    positions: torch.Tensor,
    camera_to_frame: torch.Tensor,
    project,
    opacity: torch.Tensor,
    weighted_distance: torch.Tensor,
    *,
    min_opacity: float,
    rel_tol: float,
) -> torch.Tensor:
    """(n,) bool: the ``positions`` (n, 3), as in ``open_sky_votes``, that lie in front of the camera and project onto
    a pixel where the render's ``opacity`` (H, W) is at least ``min_opacity`` and its expected hit distance
    (``weighted_distance`` (H, W), opacity-weighted as ``rasterize_frame(with_distance=True)`` returns it, divided by
    the opacity) is within ``rel_tol`` times the centre's distance from the camera centre."""
    x, y, ok, distance = _project(positions, camera_to_frame, project, opacity.shape)
    a = opacity[y[ok], x[ok]].float()
    expected = weighted_distance[y[ok], x[ok]].float() / a.clamp_min(1e-6)
    hit = torch.zeros(len(ok), dtype=torch.bool, device=ok.device)
    hit[ok] = (a >= min_opacity) & ((expected - distance[ok]).abs() <= rel_tol * distance[ok])
    return hit


def lidar_support(positions: torch.Tensor, points: torch.Tensor, radius: float) -> torch.Tensor:
    """(n,) int64 on ``positions``' device: how many of the ``points`` (m, 3) lie within ``radius`` of each of the
    ``positions`` (n, 3), both in one metric frame."""
    from scipy.spatial import cKDTree

    count = torch.zeros(len(positions), dtype=torch.int64, device=positions.device)
    if not len(positions) or not len(points):
        return count
    q = positions.detach().double().cpu().numpy()
    p = points.detach().double().cpu().numpy()
    p = p[((p >= q.min(0) - radius) & (p <= q.max(0) + radius)).all(1)]  # only returns that can count
    if len(p):
        n = cKDTree(p).query_ball_point(q, radius, return_length=True, workers=-1)
        count[:] = torch.as_tensor(n, dtype=torch.int64)
    return count


def _project(positions: torch.Tensor, camera_to_frame: torch.Tensor, project, shape) -> tuple[torch.Tensor, ...]:
    """Pixel columns and rows (n,), in-front-and-inside flags (n,) and distances from the camera centre (n,) of
    ``positions`` (n, 3) for the camera pose ``camera_to_frame`` (4, 4) and an image of ``shape`` (H, W)."""
    d = (positions.float() - camera_to_frame[:3, 3]) @ camera_to_frame[:3, :3]  # camera frame: R^T (p - c)
    px, valid = project(d)
    h, w = shape
    x, y = px[:, 0].long().to(d.device), px[:, 1].long().to(d.device)
    ok = valid.to(d.device) & (d[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return x, y, ok, d.norm(dim=-1)


def sky_carved_static_layers(
    primitives: Sequence[KelvinInstantNuRecPrimitive],
    candidates: Sequence[KelvinStaticLayer],
    batch: InstantNuRecDataBatch,
    rig_transforms: Sequence[torch.Tensor],
    *,
    max_opacity: float,
    window_px: int,
    min_votes: int,
    frame_stride: int = 1,
    min_distance: float = 0.0,
    keep_surface_votes: int = 0,
    surface_rel_tol: float = 0.1,
    surface_min_opacity: float = 0.5,
    lidar_points: torch.Tensor | None = None,
    keep_lidar_points: int = 0,
    keep_lidar_radius_m: float = 0.5,
) -> list[KelvinStaticLayer]:
    """``candidates[k]`` (chunk k's static Gaussians kept by ownership, in the reference frame) without the Gaussians
    other chunks see open sky through. ``primitives`` are the whole chunks in the reference frame
    (``rig_transforms[k]``: chunk k's frame -> reference), each with ``sky_cubemap_observed``. With ``min_distance``
    (metres; positions and poses are metric) a frame votes only for Gaussians at least that far from its camera. With
    ``keep_surface_votes`` > 0 a Gaussian that many voting frames see as a surface at its distance is kept (module
    docstring); 0 renders and decides as before. With ``keep_lidar_points`` > 0 a Gaussian with that many of the
    ``lidar_points`` (m, 3; LiDAR returns in the reference frame, metric) within ``keep_lidar_radius_m`` is kept."""
    from instant_nurec.predict.coverage_gate import _pixels
    from instant_nurec.predict.render_preview import rasterize_frame
    from instant_nurec.utils.cubemap import sample_sky_cubemap
    from ncore.sensors import CameraModel  # type: ignore

    if keep_lidar_points > 0 and lidar_points is None:
        raise ValueError("sky_carve_keep_lidar_points needs LiDAR returns (merge_primitives_and_batch lidar_points_world)")
    votes = [torch.zeros(len(c), dtype=torch.int32, device=c.positions.device) for c in candidates]
    counter = [torch.zeros_like(v) for v in votes] if keep_surface_votes > 0 else None
    for i, primitive in enumerate(primitives):
        if primitive.sky_cubemap_observed is None:
            raise ValueError("sky_carve needs every chunk's sky_cubemap_observed (made by inference)")
        dev = primitive.static_layer.positions.device
        rig_T = rig_transforms[i].to(device=dev, dtype=torch.float32)
        to_chunk = se3_matrix_inverse(rig_T, unbatch=True)
        own = primitive.static_layer.rigid_transform(to_chunk)
        here = [c.positions.float() @ to_chunk[:3, :3].T + to_chunk[:3, 3] for c in candidates]
        context = batch.context[i]
        rendering = unpack_optional(unpack_optional(context.rendering).camera)
        n_open = 0
        for f in range(0, rendering.b, frame_stride):
            if counter is None:
                _, opacity, rays = rasterize_frame(own, context, frame_index=f)
            else:
                _, opacity, rays, weighted_distance = rasterize_frame(own, context, frame_index=f, with_distance=True)
            observed = sample_sky_cubemap(primitive.sky_cubemap_observed.float(), rays[..., 3:] @ rig_T[:3, :3].T)
            open_sky = open_sky_pixels(opacity, observed[..., 0], max_opacity=max_opacity, window_px=window_px)
            n_open += int(open_sky.sum())
            if not open_sky.any() and counter is None:
                continue
            pose = tquat_to_se3_matrix(rendering.poses_tquat_startend[f]).to(rig_T)[1]  # camera -> chunk frame, end
            camera = CameraModel.from_parameters(rendering.sensor_model_parameters[f], device=dev)

            def project(d, camera=camera):
                return _pixels(camera, d)

            for j, positions in enumerate(here):
                if j != i and len(positions):
                    if open_sky.any():
                        votes[j] += open_sky_votes(positions, pose, project, open_sky, min_distance)
                    if counter is not None:
                        counter[j] += surface_votes(
                            positions, pose, project, opacity, weighted_distance,
                            min_opacity=surface_min_opacity, rel_tol=surface_rel_tol,
                        )
        logger.info("sky_carve: chunk %d frames give %d open-sky pixels", i, n_open)
    kept = []
    for k, (layer, v) in enumerate(zip(candidates, votes, strict=True)):
        drop = v >= min_votes
        if counter is not None:
            saved = drop & (counter[k] >= keep_surface_votes)
            logger.info(
                "sky_carve: chunk %d: %d of %d open-sky drops kept by surface votes (%d Gaussians have any)",
                k, int(saved.sum()), int(drop.sum()), int((counter[k] > 0).sum()),
            )
            drop &= ~saved
        if keep_lidar_points > 0:
            idx = drop.nonzero().flatten()
            support = lidar_support(layer.positions[idx], unpack_optional(lidar_points), keep_lidar_radius_m)
            saved = support >= keep_lidar_points
            logger.info(
                "sky_carve: chunk %d: %d of %d open-sky drops kept by LiDAR support (>= %d returns within %g m)",
                k, int(saved.sum()), len(idx), keep_lidar_points, keep_lidar_radius_m,
            )
            drop[idx[saved]] = False
        keep = ~drop
        logger.info("sky_carve: chunk %d keeps %d of %d static Gaussians", k, int(keep.sum()), len(layer))
        kept.append(layer.mask(keep))
    return kept
