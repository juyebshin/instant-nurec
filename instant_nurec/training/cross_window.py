# SPDX-License-Identifier: Apache-2.0
"""Cross-window supervision (``PMTIndexDatasetConfig.outside_supervision``): which pixels of a supervision frame from
outside the context window the context could have seen."""

from __future__ import annotations

from collections.abc import Sequence

import torch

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
