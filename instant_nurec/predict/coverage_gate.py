"""Coverage-gated merge (``PrimitiveMergeConfig.coverage_gate``): ReMemSplat's spatial memory, without training.

ReMemSplat (An et al., arXiv 2612.17335, Sec. 3.3 and App. D.1, the "hard mask" variant of Tab. 8) renders the scene
built so far into each view of a new chunk and makes new Gaussians only where that render is transparent or wrong.
Here the same rule is applied to an untrained model's outputs at merge time:

- chunks are merged in time order, and chunk 0 is kept whole;
- for chunk k, the static layer kept so far (chunks < k) is rendered into each of chunk k's context frames with chunk
  k's sky and affine, and compared with the input image;
- a cell of ``coverage_cell_px`` pixels is covered when its mean opacity is at least ``coverage_min_opacity`` and its
  mean absolute RGB error (colours in [0, 1]) is at most ``coverage_max_error``;
- chunk k's static Gaussians whose source pixel lies in a covered cell are dropped. A Gaussian's source view is the
  chunk k view whose camera centre is nearest its ray origin (``source_origins``), and its source pixel the projection
  of its ray direction in that view.

It replaces frustum ownership: every Gaussian that is not gated is kept. Dynamic layers, sky and affine are merged as
before. The paper trains with this mask; whether the rule helps an untrained model is what it is built to measure.
"""

from __future__ import annotations

import logging

from collections.abc import Callable, Sequence
from dataclasses import replace

import torch
import torch.nn.functional as F

from instant_nurec.primitives.kelvin_primitive import KelvinInstantNuRecPrimitive, KelvinStaticLayer
from instant_nurec.utils.batch import InstantNuRecDataBatch
from instant_nurec.utils.geometry import se3_matrix_inverse, tquat_to_se3_matrix
from instant_nurec.utils.misc import unpack_optional


logger = logging.getLogger(__name__)

# camera-frame ray directions (m, 3) -> (pixel x, y (m, 2) integer, valid (m,))
Projector = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def covered_cells(
    rgb: torch.Tensor,
    opacity: torch.Tensor,
    target: torch.Tensor,
    *,
    cell_px: int,
    min_opacity: float,
    max_error: float,
) -> torch.Tensor:
    """(H, W) bool, True on the pixels of covered cells. ``rgb`` and ``target`` (H, W, 3) in [0, 1], ``opacity``
    (H, W) or (H, W, 1). Cells tile the image from the top-left corner; edge cells average their pixels only."""
    h, w = rgb.shape[:2]
    error = (rgb.float() - target.float()).abs().mean(-1)
    planes = torch.stack([torch.ones_like(error), opacity.float().reshape(h, w), error])
    planes = F.pad(planes, (0, -w % cell_px, 0, -h % cell_px))
    n_rows, n_cols = planes.shape[1] // cell_px, planes.shape[2] // cell_px
    sums = planes.reshape(3, n_rows, cell_px, n_cols, cell_px).sum((2, 4))
    covered = (sums[1] / sums[0] >= min_opacity) & (sums[2] / sums[0] <= max_error)
    return covered.repeat_interleave(cell_px, 0).repeat_interleave(cell_px, 1)[:h, :w]


def covered_source_mask(
    positions: torch.Tensor,
    origins: torch.Tensor,
    centres: torch.Tensor,
    rotations: torch.Tensor,
    projectors: Sequence[Projector],
    covered: Sequence[torch.Tensor],
) -> torch.Tensor:
    """(n,) bool, True for the Gaussians whose source pixel is covered. ``positions`` and ``origins`` (n, 3) are in the
    frame of ``centres`` (V, 3) and ``rotations`` (V, 3, 3), the cameras' centres and camera-to-frame rotations.
    View v's ``projectors[v]`` maps camera-frame directions to pixels, and ``covered[v]`` is its (H, W) mask. A
    Gaussian whose ray does not land in its source view's image counts as not covered."""
    view = torch.cdist(origins.float(), centres.float()).argmin(1)
    hit = torch.zeros(len(positions), dtype=torch.bool, device=positions.device)
    for v, (project, mask) in enumerate(zip(projectors, covered, strict=True)):
        idx = (view == v).nonzero().flatten()
        if not len(idx):
            continue
        directions = (positions[idx].float() - origins[idx].float()) @ rotations[v].float()  # R^T (p - o)
        pixels, valid = project(directions)
        x, y = pixels[:, 0].long().to(positions.device), pixels[:, 1].long().to(positions.device)
        h, w = mask.shape
        valid = valid.to(positions.device) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        hit[idx[valid]] = mask.to(positions.device)[y[valid], x[valid]]
    return hit


def coverage_gated_static_layers(
    primitives: Sequence[KelvinInstantNuRecPrimitive],
    batch: InstantNuRecDataBatch,
    rig_transforms: Sequence[torch.Tensor],
    *,
    cell_px: int,
    min_opacity: float,
    max_error: float,
) -> list[KelvinStaticLayer]:
    """Each chunk's static layer after the gate, without ``source_origins``. ``primitives`` are already in the
    reference frame (``rig_transforms[k]``: chunk k's frame -> reference) and their static layers carry
    ``source_origins`` (``KelvinInferenceModel.reconstruct(tag_sources=True)``)."""
    from instant_nurec.predict.render_preview import render_composited_frame
    from ncore.sensors import CameraModel  # type: ignore

    kept: list[KelvinStaticLayer] = []
    for k, primitive in enumerate(primitives):
        layer = primitive.static_layer
        if layer.source_origins is None:
            raise ValueError("coverage_gate needs each static Gaussian's ray origin (reconstruct with tag_sources)")
        if k == 0 or not len(layer) or not len(kept):
            kept.append(layer)
            continue
        context = batch.context[k]
        rendering = unpack_optional(unpack_optional(context.rendering).camera)
        targets = unpack_optional(unpack_optional(unpack_optional(context.data.camera).labels).rgb)
        rig_T = rig_transforms[k].to(device=layer.positions.device, dtype=torch.float32)
        scene = KelvinInstantNuRecPrimitive(
            static_layer=replace(KelvinStaticLayer.concatenate(kept), source_origins=None),
            dynamic_layers=[],
            sky_cubemap=primitive.sky_cubemap,
            sky_cubemap_mask=primitive.sky_cubemap_mask,
            affine_matrix=primitive.affine_matrix,
        ).rigid_transform(se3_matrix_inverse(rig_T, unbatch=True))
        covered, centres, rotations, projectors = [], [], [], []
        for f in range(rendering.b):
            rgb, opacity, _ = render_composited_frame(scene, context, frame_index=f)
            covered.append(covered_cells(rgb, opacity, targets[f].to(rgb.device), cell_px=cell_px,
                                         min_opacity=min_opacity, max_error=max_error))
            T = rig_T @ tquat_to_se3_matrix(rendering.poses_tquat_startend[f]).to(rig_T)  # (2, 4, 4) start, end
            centres.append(T[1, :3, 3])
            rotations.append(T[1, :3, :3])
            camera = CameraModel.from_parameters(rendering.sensor_model_parameters[f], device=layer.positions.device)
            w, h = (int(v) for v in camera.resolution.tolist())
            assert (h, w) == tuple(covered[-1].shape), (h, w, covered[-1].shape)
            projectors.append(lambda d, camera=camera: _pixels(camera, d))
        del scene
        hit = covered_source_mask(layer.positions, layer.source_origins, torch.stack(centres), torch.stack(rotations),
                                  projectors, covered)
        logger.info("coverage_gate: chunk %d keeps %d of %d static Gaussians (%.1f %% of its frames' pixels covered)",
                    k, int((~hit).sum()), len(layer), 100.0 * float(torch.stack(covered).float().mean()))
        kept.append(layer.mask(~hit))
    return [replace(layer, source_origins=None) for layer in kept]


def _pixels(camera, directions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    result = camera.camera_rays_to_pixels(directions)
    return result.pixels, result.valid_flag
