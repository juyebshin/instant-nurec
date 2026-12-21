# SPDX-License-Identifier: Apache-2.0
"""Cross-window supervision (``PMTIndexDatasetConfig.outside_supervision``): which pixels of a supervision frame from
outside the context window the context could have seen, and the reprojection loss (``loss.outside_reprojection``)
that checks those frames' rendered depth against the context frames' depth labels."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from instant_nurec.training.renderer import RenderOutput
from instant_nurec.utils.batch import DataAndRenderingBatch
from instant_nurec.utils.geometry import se3_matrix_inverse, tquat_to_se3_matrix
from instant_nurec.utils.misc import unpack_optional
from instant_nurec.utils.types import RayFlags
from ncore.sensors import CameraModel


def observed_space_mask(
    points: torch.Tensor,
    frames: Sequence[tuple[CameraModel, torch.Tensor, torch.Tensor]],
    rel_tol: float = 0.05,
    abs_tol_m: float = 0.5,
) -> torch.Tensor:
    """(N,) bool: the point lies where some context frame looked, on or in front of what it saw.

    frames: (camera model, (4, 4) camera-to-world pose, (H, W) label ray distance, 0 = none / sky). A point counts
    when it projects inside a frame and its distance from that camera is <= label * (1 + rel_tol) + abs_tol_m, or the
    label there is 0 (sky: free space). Floaters in observed free space count, so they are supervised; points behind
    every observed surface or outside every frame do not.
    """
    seen = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    for camera_model, T_cam_world, distance in frames:
        T_world_cam = se3_matrix_inverse(T_cam_world, unbatch=True)
        cam_points = points @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]
        front = torch.nonzero(cam_points[:, 2] > 0, as_tuple=True)[0]
        if len(front) == 0:
            continue
        projected = camera_model.camera_rays_to_pixels(cam_points[front])
        px = projected.pixels.to(points.device).long()
        h, w = distance.shape
        inside = projected.valid_flag.to(points.device) & (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        front, px = front[inside], px[inside]
        label = distance[px[:, 1], px[:, 0]]
        reach = torch.linalg.norm(points[front] - T_cam_world[:3, 3], dim=-1)
        seen[front[(label <= 0) | (reach <= label * (1 + rel_tol) + abs_tol_m)]] = True
    return seen


@torch.no_grad()
def invalidate_unobserved(
    output: RenderOutput,
    supervision: DataAndRenderingBatch,
    context: DataAndRenderingBatch,
    frames: Sequence[int],
    min_opacity: float = 0.5,
) -> float:
    """Mark INVALID the pixels of supervision ``frames`` whose rendered point (opacity > min_opacity, expected
    distance) the context did not observe (observed_space_mask). Returns the kept fraction of their pixels."""
    rendering = unpack_optional(unpack_optional(supervision.rendering).camera)
    flags = unpack_optional(unpack_optional(supervision.data.camera).labels.flags)
    ctx_rendering = unpack_optional(unpack_optional(context.rendering).camera)
    ctx_distance = unpack_optional(unpack_optional(context.data.camera).labels.metric_distance)
    ctx_frames = [
        (
            CameraModel.from_parameters(ctx_rendering.sensor_model_parameters[f]),
            tquat_to_se3_matrix(ctx_rendering.poses_tquat_startend[f, 1], unbatch=True).float(),
            ctx_distance[f, ..., 0].float(),
        )
        for f in range(ctx_rendering.b)
    ]
    kept = total = 0
    for f in frames:
        opacity = output.opacity[f, ..., 0]
        hit = opacity > min_opacity
        rays = rendering.rays[f].float()
        distance = output.distance[f, ..., 0] / opacity.clamp_min(1.0e-6)
        points = (rays[..., :3] + rays[..., 3:] * distance[..., None])[hit]
        keep = torch.zeros_like(hit)
        keep[hit] = observed_space_mask(points.float(), ctx_frames)
        flags[f][~keep] |= int(RayFlags.INVALID)
        kept += int(keep.sum())
        total += keep.numel()
    return kept / max(total, 1)


# (camera model, (4, 4) camera-to-world pose, (H, W) label ray distance (0 = sky or none), (H, W) bool sky,
#  (H, W) bool ignore)
LabelledFrame = tuple[CameraModel, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
FRONT, NEAR, BEHIND, EXCLUDED, UNPROJECTABLE = range(5)
CATEGORIES = ("front", "near", "behind", "excluded", "unprojectable")


def _dilate(mask: torch.Tensor, px: int) -> torch.Tensor:
    return F.max_pool2d(mask[None, None].float(), 2 * px + 1, stride=1, padding=px)[0, 0] > 0


@torch.autocast("cuda", enabled=False)  # bf16 projection is off by pixels (p99 ~26 px): beats the edge guard
def reprojection_loss_per_point(
    points: torch.Tensor,
    frames: Sequence[LabelledFrame],
    rel_tol: float = 0.05,
    abs_tol_m: float = 0.5,
    distance_min_m: float = 0.1,
    max_distance_m: float = 50.0,
    min_front_views: int = 2,
    min_front_share: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Check differentiable world ``points`` (N, 3) against labelled frames' depth. Only each point's distance r from
    a frame's camera carries gradient; the (nearest) pixel lookup does not.

    Per frame, at the point's pixel with label L and Lmin = the 3x3 min of the label (guards depth edges; sky as
    +inf, so sky is unbounded free space). Sky is eroded and ignored pixels (ego, MOVABLE) dilated by 2 px; pixels
    with no label and no sky are ignored.
      front  (in observed free space): r < thr = Lmin (1 - rel_tol) - abs_tol_m -> relu(1/r - 1/thr), 1/thr = 0 on sky
      near   (on the surface, L < max_distance_m): |r - L| <= rel_tol L + abs_tol_m -> |1/r - 1/L|
      behind (occluded from this frame), or in an edge band: no term.
    A point is a floater (FRONT) when >= min_front_views frames and >= min_front_share of its front + near frames
    say front; its loss is then the mean of its front terms. Otherwise its loss is the mean of its near terms (NEAR),
    else none. Returns (loss (N,), has_term (N,) bool, category (N,) uint8: FRONT, NEAR, else BEHIND if some frame
    saw it behind, else EXCLUDED (projected only into ignored pixels, edge bands or one lone front view), else
    UNPROJECTABLE (inside no frame))."""
    points = points.float()
    n = len(points)
    device = points.device
    sums = torch.zeros((2, n), device=device)  # front, near
    counts = torch.zeros((2, n), device=device)
    behind_any = torch.zeros(n, dtype=torch.bool, device=device)
    projected_any = torch.zeros(n, dtype=torch.bool, device=device)
    for camera_model, T_cam_world, label, sky, ignore in frames:
        T_cam_world, label = T_cam_world.float(), label.float()
        h, w = label.shape
        with torch.no_grad():
            T_world_cam = se3_matrix_inverse(T_cam_world, unbatch=True)
            cam_points = points.detach() @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]
            front_of_cam = torch.nonzero(cam_points[:, 2] > 0, as_tuple=True)[0]
            if len(front_of_cam) == 0:
                continue
            projected = camera_model.camera_rays_to_pixels(cam_points[front_of_cam])
            px = projected.pixels.to(device).long()
            inside = projected.valid_flag.to(device) & (px[:, 0] >= 0) & (px[:, 0] < w)
            inside &= (px[:, 1] >= 0) & (px[:, 1] < h)
            idx, px = front_of_cam[inside], px[inside]
            if len(idx) == 0:
                continue
            projected_any[idx] = True
            sky_core = sky & ~_dilate(~sky, 2)
            ignored = _dilate(ignore, 2) | ((label <= 0) & ~sky_core)  # incl. sky's eroded rim
            pooled = torch.where(label > 0, label, torch.full_like(label, float("inf")))
            pooled = torch.where(sky_core, torch.full_like(label, float("inf")), pooled)
            label_min = -F.max_pool2d(-pooled[None, None], 3, stride=1, padding=1)[0, 0]
            v, u = px[:, 1], px[:, 0]
            L, Lmin, ign, on_sky = label[v, u], label_min[v, u], ignored[v, u], sky_core[v, u]
            thr = Lmin * (1 - rel_tol) - abs_tol_m  # inf on sky
            r0 = torch.linalg.norm(points.detach()[idx] - T_cam_world[:3, 3], dim=-1)
            is_front = ~ign & (r0 < thr)
            is_near = ~ign & ~on_sky & (L > 0) & (L < max_distance_m) & ((r0 - L).abs() <= rel_tol * L + abs_tol_m)
            behind_any[idx[~ign & ~is_front & ~is_near & (r0 > L * (1 + rel_tol) + abs_tol_m)]] = True
            inv_thr = torch.where(torch.isinf(thr), torch.zeros_like(thr), thr.clamp_min(distance_min_m).reciprocal())
        for k, sel, inv_target in ((0, is_front, inv_thr), (1, is_near, L.clamp_min(distance_min_m).reciprocal())):
            if not sel.any():
                continue
            r = torch.linalg.norm(points[idx[sel]] - T_cam_world[:3, 3], dim=-1).clamp_min(distance_min_m)
            term = r.reciprocal() - inv_target[sel]
            term = term.clamp_min(0) if k == 0 else term.abs()
            sums[k] = sums[k].index_add(0, idx[sel], term)
            counts[k] = counts[k].index_add(0, idx[sel], torch.ones_like(term))
    n_front, n_near = counts
    floater = (n_front >= min_front_views) & (n_front >= min_front_share * (n_front + n_near))
    near = ~floater & (n_near > 0)
    loss = torch.where(floater, sums[0] / n_front.clamp_min(1), torch.where(near, sums[1] / n_near.clamp_min(1), 0.0))
    category = torch.full((n,), UNPROJECTABLE, dtype=torch.uint8, device=device)
    category[projected_any] = EXCLUDED
    category[behind_any & ~floater & ~near] = BEHIND
    category[near] = NEAR
    category[floater] = FRONT
    return loss, floater | near, category


def outside_reprojection_loss(
    output: RenderOutput,
    supervision: DataAndRenderingBatch,
    context: DataAndRenderingBatch,
    frames: Sequence[int],
    pixels: int,
    rel_tol: float,
    abs_tol_m: float,
    distance_min_m: float,
    max_distance_m: float,
    min_opacity: float = 0.1,
    edge_ratio: float = 1.1,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Reprojection loss of the outside supervision ``frames``. Per frame, ``pixels`` random rendered pixels with
    opacity > min_opacity, not flagged INVALID by the dataset (ego, box-masked movers) and not on a depth edge of the
    render (3x3 max / min expected distance > edge_ratio: blended depth of a silhouette is no surface) are unprojected
    at their expected distance (gradient through distance and opacity) and checked against every context frame's
    depth label (reprojection_loss_per_point; context pixels flagged INVALID / HARMONIZED / VEHICLE_SEMANTIC are
    ignored). Each point's loss is weighted by its (detached) opacity, so faint floaters count less but still count.
    Returns (opacity-weighted mean loss over points with a term, or None if none; fraction of points per category)."""
    rendering = unpack_optional(unpack_optional(supervision.rendering).camera)
    flags = unpack_optional(unpack_optional(supervision.data.camera).labels.flags)
    ctx_rendering = unpack_optional(unpack_optional(context.rendering).camera)
    ctx_labels = unpack_optional(context.data.camera).labels
    ctx_distance = unpack_optional(ctx_labels.metric_distance)
    ctx_flags = unpack_optional(ctx_labels.flags)
    device = output.distance.device
    skip = int(RayFlags.INVALID | RayFlags.HARMONIZED | RayFlags.VEHICLE_SEMANTIC)
    ctx_frames = [
        (
            CameraModel.from_parameters(ctx_rendering.sensor_model_parameters[f], device=device),
            tquat_to_se3_matrix(ctx_rendering.poses_tquat_startend[f, 1], unbatch=True).float(),
            ctx_distance[f, ..., 0].float(),
            (ctx_flags[f, ..., 0] & int(RayFlags.SKY_SEMANTIC)) != 0,
            (ctx_flags[f, ..., 0] & skip) != 0,
        )
        for f in range(ctx_rendering.b)
    ]
    points, weights = [], []
    for f in frames:
        opacity = output.opacity[f, ..., 0].float()
        distance = output.distance[f, ..., 0].float() / opacity.clamp_min(1.0e-6)
        with torch.no_grad():
            hit = opacity > min_opacity
            d = distance.detach()  # pooled over hit pixels only: a floater's rim against empty pixels is no blend
            hi = F.max_pool2d(torch.where(hit, d, 0.0)[None, None], 3, stride=1, padding=1)[0, 0]
            lo = -F.max_pool2d(-torch.where(hit, d, float("inf"))[None, None], 3, stride=1, padding=1)[0, 0]
            usable = hit & ((flags[f, ..., 0] & int(RayFlags.INVALID)) == 0) & ~(hi > edge_ratio * lo)
            candidates = torch.nonzero(usable.reshape(-1))[:, 0]
        if len(candidates) == 0:
            continue
        pick = candidates[torch.randperm(len(candidates), device=candidates.device)[:pixels]]
        rays = rendering.rays[f].float().reshape(-1, 6)[pick]
        points.append(rays[:, :3] + rays[:, 3:] * distance.reshape(-1)[pick, None])
        weights.append(opacity.detach().reshape(-1)[pick])
    if not points:
        return None, {}
    loss, has_term, category = reprojection_loss_per_point(
        torch.cat(points), ctx_frames, rel_tol, abs_tol_m, distance_min_m, max_distance_m
    )
    fractions = {name: float((category == c).float().mean()) for c, name in enumerate(CATEGORIES)}
    if not has_term.any():
        return None, fractions
    weight = torch.cat(weights)[has_term]
    return (loss[has_term] * weight).sum() / weight.sum(), fractions
