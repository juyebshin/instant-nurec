"""Per-view (local) render loss for a presence-split Gaussian head (``TrainingLossConfig.render_local``).

The composite render trains density only through the sum of every input view's pixel-aligned copies, so the head
learned to make a copy transparent when another view sees its surface from closer
(outputs/merge_diag/opacity_ramp/CONSENSUS.md). With ``KelvinDPTDecoderConfig.presence_split`` the static layer
carries a separate presence opacity. This loss asks that presence to cover each view's own viewpoint: one of the
window's own supervision frames (never an outside frame) is re-rendered from only the static copies made by cameras
near it (source-camera distance within the nearest one + ``band_m``), with the presence as opacity and every other
field detached, and scored by the training render losses on the pixels the composite render marks opaque or labels
sky. Pixels the composite leaves transparent and not sky are ignored, so the presence is not asked to fill holes the
composite keeps.

The detach isolates the presence row at the head only. The presence and selection rows share the head's trunk and
the encoder, and the presence logit sits inside the composite logit, so this loss's updates also move the composite
render.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields, replace

import torch

from torch.utils.checkpoint import checkpoint

from instant_nurec.primitives.kelvin_primitive import KelvinDynamicLayer, KelvinInstantNuRecPrimitive, KelvinStaticLayer
from instant_nurec.training.renderer import RenderOutput, _render_supervision_frame
from instant_nurec.utils.batch import CameraFrameLabels, DataAndRenderingBatch
from instant_nurec.utils.misc import unpack_optional
from instant_nurec.utils.types import RayFlags


GATE_OPACITY = 0.5


def local_copies(layer: KelvinStaticLayer, centre: torch.Tensor, band_m: float) -> torch.Tensor:
    """Mask of the copies whose source camera is within the nearest source distance + ``band_m`` of ``centre``."""
    distance = (unpack_optional(layer.source_origins) - centre).norm(dim=-1)
    return distance <= distance.min() + band_m


def presence_layer(layer: KelvinStaticLayer, keep: torch.Tensor) -> KelvinStaticLayer:
    """``layer``'s kept copies with the presence as opacity; every other field is detached."""
    return KelvinStaticLayer(
        positions=layer.positions[keep].detach(), rotations=layer.rotations[keep].detach(),
        scales=layer.scales[keep].detach(), rgb=layer.rgb[keep].detach(),
        densities=unpack_optional(layer.presence)[keep],
    )


def _detached(layer: KelvinDynamicLayer) -> KelvinDynamicLayer:
    return replace(layer, **{f.name: getattr(layer, f.name).detach() for f in fields(layer)
                             if isinstance(getattr(layer, f.name), torch.Tensor)})


def gated_flags(flags: torch.Tensor, composite_opacity: torch.Tensor) -> torch.Tensor:
    """A copy of ``flags`` with INVALID added where the composite opacity is <= GATE_OPACITY and the label is not
    sky."""
    sky = (flags & int(RayFlags.SKY_SEMANTIC)) == int(RayFlags.SKY_SEMANTIC)
    ignored = (composite_opacity.reshape(sky.shape) <= GATE_OPACITY) & ~sky
    return torch.where(ignored, flags | int(RayFlags.INVALID), flags)


def _frame(supervision: DataAndRenderingBatch, f: int, composite_opacity: torch.Tensor) -> DataAndRenderingBatch:
    """Supervision frame ``f`` alone, with gated label flags (the composite pass's flags are not touched)."""
    data = unpack_optional(supervision.data.camera)[f : f + 1]
    labels = data.labels
    if labels.flags is not None:
        labels = replace(labels, flags=gated_flags(labels.flags, composite_opacity.detach()))
    rendering = unpack_optional(supervision.rendering)
    return replace(
        supervision,
        data=replace(supervision.data, camera=replace(data, labels=labels)),
        rendering=replace(rendering, camera=unpack_optional(rendering.camera)[f : f + 1]),
    )


def has_rgb_pixels(labels: CameraFrameLabels) -> bool:
    """Whether ``labels`` keep any pixel the rgb render loss scores (its mean over none is NaN)."""
    return bool((labels.get_mask_flags_all(RayFlags.RGB_LABEL) & labels.get_mask_flags_none(RayFlags.INVALID)).any())


def local_render_loss(
    primitive: KelvinInstantNuRecPrimitive,
    supervision: DataAndRenderingBatch,
    composite: RenderOutput,
    losses,
    *,
    frames: Sequence[int],
    n_frames: int,
    band_m: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor | None:
    """Mean over up to ``n_frames`` random frames of ``frames`` of the weighted render losses (``losses``:
    ``TrainingLosses``; rgb / lpips / distance / background at their configured weights) of the presence-only local
    render described in the module docstring. ``frames`` are the window's own supervision frames: an outside frame
    has no viewpoint of its own to cover. A frame left with no scored rgb pixel after the gate is skipped; None when
    no frame is left."""
    static = primitive.static_layer
    if static.presence is None or static.source_origins is None:
        raise ValueError("render_local needs a presence-split head (static layer presence and source_origins)")
    rendering = unpack_optional(unpack_optional(supervision.rendering).camera)
    frames = list(frames)
    picks = [frames[i] for i in torch.randperm(len(frames), generator=generator)[:n_frames].tolist()]
    weights = {name: float(getattr(losses.config, name)) for name in ("rgb", "lpips", "distance", "background")}
    dynamic = [_detached(layer) for layer in primitive.dynamic_layers]
    terms = []
    for f in picks:
        frame = _frame(supervision, f, composite.opacity[f])
        if not has_rgb_pixels(unpack_optional(frame.data.camera).labels):
            continue
        centre = rendering.rays[f][..., :3].reshape(-1, 3).float().mean(0)
        local = KelvinInstantNuRecPrimitive(
            static_layer=presence_layer(static, local_copies(static, centre, band_m)), dynamic_layers=dynamic,
            sky_cubemap=primitive.sky_cubemap.detach(), affine_matrix=primitive.affine_matrix.detach(),
        )
        rgb, opacity, distance, sky = checkpoint(
            _render_supervision_frame, local, frame, 0, False, use_reentrant=False
        )
        output = RenderOutput(rgb=rgb[None], opacity=opacity[None], distance=distance[None], sky_rgb=sky[None])
        values, _ = losses._render_losses(output, frame)
        terms.append(sum(value * weights[name] for name, value in values.items()))
    return torch.stack(terms).mean() if terms else None
