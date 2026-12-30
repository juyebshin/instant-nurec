"""Proximity rendering of a chunked log from each frame's nearest copies (``PredictConfig.proximity_render``).

Every input view makes one pixel-aligned copy of each surface it sees. The static head gives a surface's opacity to
the copy from the view nearest that surface, so on a forward drive a chunk's early frames have transparent copies
and the merged export draws them from copies made 13-55 m away (outputs/merge_diag/opacity_ramp/CONSENSUS.md).

This renderer keeps each chunk's copies separate, tagged with the camera that made them (``source_origins``), and
adds the chunk's own-last copies (``KelvinInferenceModel.reconstruct(own_last=True)``: each view taken from a pass
that ends at it, so its copies stay opaque). A presence-split head's presence copies (``presence_copies``) stand in
for them, with no extra pass. A frame is drawn as follows:

- presence: the opacity of its owner chunk (the chunk whose context span holds the frame's time) rendered alone;
- colour where that opacity exceeds ``GUARD_OPACITY``: copies in bands of source-camera distance from the frame's
  camera, nearest band first. The nearest band holds the copies within ``NEAREST_BAND_M`` of the nearest source
  camera, and its copies from the nearest source's chunk go before other chunks' (stops). The later bands reach
  ``MID_BAND_M`` and then ``FAR_BAND_M``. In each band the normal copies go first and the own-last copies fill
  what they leave transparent; each band fills only what the bands before it left transparent;
- elsewhere (sky, holes): the owner chunk rendered alone.

The owner chunk's sky is used throughout, and the merged scene's affine. All colours are mapped into that affine as
the merge does. ``render`` draws the static layer and sky only. ``render_dynamic`` (``PredictConfig.
proximity_render_dynamic``) also draws the merged scene's dynamic layers as ``render_composited_frame`` draws them,
at the frame's mid-exposure time: the static selection above and the dynamic Gaussians are rasterised apart and
composited per pixel, the one with the nearer expected ray distance in front (``depth_composite``). One joint
rasterisation is not possible because the static colour is a per-pixel choice among several rasterisations (bands,
owner), not one set of Gaussians. This is a viewpoint-dependent renderer, so it does not give a better static PLY.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from instant_nurec.predict.primitive_merge import KelvinPrimitiveMerge
from instant_nurec.predict.render_preview import (
    _camera_affine_index,
    composite_sky_and_affine,
    rasterize_frame,
    visible_dynamic_gaussians,
)
from instant_nurec.primitives.kelvin_primitive import (
    KelvinDynamicLayer,
    KelvinInstantNuRecPrimitive,
    KelvinStaticLayer,
)
from instant_nurec.utils.batch import DataAndRenderingBatch
from instant_nurec.utils.cubemap import rotate_sky_cubemap, sample_sky_cubemap
from instant_nurec.utils.geometry import se3_matrix_inverse, tquat_to_se3_matrix
from instant_nurec.utils.misc import unpack_optional
from instant_nurec.utils.types import RigTrajectories


NEAREST_BAND_M = 1.5
MID_BAND_M = 5.0
FAR_BAND_M = 20.0
GUARD_OPACITY = 0.5
# a chunk joins a frame's pool when one of its cameras is within FAR_BAND_M + this of one of the owner's cameras
# (covers frames between context exposures at up to ~30 m/s)
CANDIDATE_MARGIN_M = 15.0
_RENDER_FIELDS = ("positions", "rotations", "scales", "densities", "rgb", "source_origins")


def slim_layer(layer: KelvinStaticLayer, device: torch.device | str) -> KelvinStaticLayer:
    """``layer`` on ``device`` with only the fields the renderer reads."""
    return KelvinStaticLayer(**{name: getattr(layer, name).to(device) for name in _RENDER_FIELDS})


def presence_copies(layer: KelvinStaticLayer, prune_threshold: float) -> KelvinStaticLayer:
    """A presence-split chunk's own-last stand-in: its copies with the presence as opacity, pruned by the presence
    (one pass, no prefix passes; ``KelvinDPTDecoderConfig.presence_split``). Pass the layer before the export
    prune, which drops copies by the composite opacity: those are the copies the presence is there to keep."""
    if layer.presence is None:
        raise ValueError("presence_copies needs a static layer with presence (a presence-split head)")
    return replace(layer, densities=layer.presence).mask(layer.presence[:, 0] > prune_threshold)


@dataclass(kw_only=True)
class ProximityChunk:
    """One chunk in the merged scene's reference frame and colour space."""

    base: KelvinStaticLayer  # the chunk's static copies (as exported per chunk), with source_origins
    own_last: KelvinStaticLayer  # its own-last (or presence) copies, with source_origins
    sky_cubemap: torch.Tensor  # the chunk's own observed sky
    span_us: tuple[int, int]  # first and last end-of-exposure time of its context frames
    centres: torch.Tensor  # (n_views, 3) context camera centres


def build_proximity_chunks(
    base: list[KelvinInstantNuRecPrimitive],
    own_last: list[KelvinStaticLayer],
    context_rigs: list[RigTrajectories],
    spans_us: list[tuple[int, int]],
    centres: list[torch.Tensor],
    y_inv_matrices: list[torch.Tensor],
    device: torch.device | str = "cpu",
) -> list[ProximityChunk]:
    """Chunks moved into the first chunk's frame and mapped by the merge's ``y_inv_matrices`` into its affine.

    ``base`` / ``own_last`` / ``centres`` are in each chunk's own frame; the transforms are the merge's
    (``KelvinPrimitiveMerge.merge_primitives_and_batch``).
    """
    T_world_ref = se3_matrix_inverse(context_rigs[0].T_world_base)
    chunks = []
    for prim, own, rig, span, centre, y in zip(base, own_last, context_rigs, spans_us, centres, y_inv_matrices,
                                               strict=True):
        T = (T_world_ref @ rig.T_world_base).to(device=prim.device(), dtype=torch.float32)
        moved = prim.rigid_transform(T)
        y = y.to(moved.device())
        moved.color_transform(y)  # static rgb, sky (and dynamic rgb, unused)
        own_moved = own.rigid_transform(T.to(own.device()))
        own_moved = KelvinPrimitiveMerge._color_transform_static(own_moved, y.to(own_moved.device()))
        chunks.append(ProximityChunk(
            base=slim_layer(moved.static_layer, device),
            own_last=slim_layer(own_moved, device),
            sky_cubemap=moved.sky_cubemap.to(device),
            span_us=(int(span[0]), int(span[1])),
            centres=(centre.to(T) @ T[:3, :3].T + T[:3, 3]).to(device),
        ))
    return chunks


def _band_masks(layer: KelvinStaticLayer, chunk_ids: torch.Tensor, centre: torch.Tensor) -> list[torch.Tensor]:
    """Nearest band (nearest source's chunk, then other chunks), mid band, far band, by source-camera distance."""
    distance = (layer.source_origins - centre).norm(dim=1)
    i0 = distance.argmin()
    nearest = float(distance[i0]) + NEAREST_BAND_M
    mid = max(MID_BAND_M, nearest)
    own_chunk = chunk_ids == chunk_ids[i0]
    in_nearest = distance <= nearest
    return [in_nearest & own_chunk, in_nearest & ~own_chunk, (distance > nearest) & (distance <= mid),
            (distance > mid) & (distance <= FAR_BAND_M)]


def depth_composite(
    a: tuple[torch.Tensor, torch.Tensor, torch.Tensor], b: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two rasterised layers, each (premultiplied foreground (H, W, 3), opacity (H, W), opacity-weighted ray distance
    (H, W)), composited per pixel with the nearer expected distance (weighted distance / opacity) in front, ``a`` on
    ties. Returns foreground and opacity. A transparent layer has expected distance 0, which puts it in front, where
    it adds nothing."""
    (a_fg, a_alpha, a_distance), (b_fg, b_alpha, b_distance) = a, b
    a_first = a_distance / a_alpha.clamp_min(1e-6) <= b_distance / b_alpha.clamp_min(1e-6)
    fg = torch.where(a_first[..., None], a_fg + (1.0 - a_alpha)[..., None] * b_fg,
                     b_fg + (1.0 - b_alpha)[..., None] * a_fg)
    return fg, a_alpha + b_alpha - a_alpha * b_alpha


class ProximityRenderer:
    """Renders frames of the merged scene's reference frame from the chunks' nearest copies (module docstring)."""

    def __init__(
        self,
        chunks: list[ProximityChunk],
        affine_matrix: torch.Tensor,
        device: torch.device,
        dynamic_layers: list[KelvinDynamicLayer] | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("ProximityRenderer needs at least one chunk")
        self.chunks = chunks
        self.affine_matrix = affine_matrix.to(device)
        self.device = device
        self.dynamic_layers = dynamic_layers  # the merged scene's, for render_dynamic; not in the sidecar
        self._owner: int | None = None
        self._pool: dict | None = None

    def owner(self, timestamp_us: int) -> int:
        """The chunk whose context span holds ``timestamp_us``; else the chunk nearest in time."""
        gaps = [max(c.span_us[0] - timestamp_us, timestamp_us - c.span_us[1], 0) for c in self.chunks]
        return min(range(len(gaps)), key=gaps.__getitem__)

    def candidates(self, owner: int) -> list[int]:
        """Chunks with a camera within ``FAR_BAND_M + CANDIDATE_MARGIN_M`` of one of the owner's cameras."""
        centres = self.chunks[owner].centres
        return [j for j, c in enumerate(self.chunks)
                if j == owner or float(torch.cdist(c.centres, centres).min()) <= FAR_BAND_M + CANDIDATE_MARGIN_M]

    def _pool_for(self, owner: int) -> dict:
        if self._owner != owner:
            self._pool = None
            torch.cuda.empty_cache()
            ids = self.candidates(owner)
            pool: dict = {"single": slim_layer(self.chunks[owner].base, self.device),
                          "sky": self.chunks[owner].sky_cubemap.to(self.device)}
            for name in ("base", "own_last"):
                layers = [getattr(self.chunks[j], name) for j in ids]
                pool[name] = slim_layer(KelvinStaticLayer.concatenate(layers), self.device)
                pool[f"{name}_chunk"] = torch.repeat_interleave(
                    torch.tensor(ids, device=self.device), torch.tensor([len(x) for x in layers], device=self.device))
            self._owner, self._pool = owner, pool
        return self._pool

    @torch.inference_mode()
    def compose(
        self, raster, centre: torch.Tensor, timestamp_us: int, affine: torch.Tensor,
        dynamic: KelvinStaticLayer | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The module docstring's frame for any camera: ``raster(layer) -> (foreground (H, W, 3), opacity (H, W),
        world ray directions (H, W, 3))`` rasterises a static layer through that camera, ``centre`` is its centre
        and ``affine`` (3, 4) its ISP. Returns composed RGB (H, W, 3), presence opacity (H, W) and sampled sky.

        ``dynamic``: Gaussians (the dynamic layers at the frame's time) composited with the static selection by
        ``depth_composite``; ``raster(layer, with_distance=True)`` must then also return the opacity-weighted ray
        distance (H, W), and the returned opacity is the presence joined with the dynamic opacity. An empty
        ``dynamic`` draws the static-only frame."""
        if dynamic is not None and not len(dynamic):
            dynamic = None
        pool = self._pool_for(self.owner(timestamp_us))
        centre = centre.to(device=self.device, dtype=torch.float32)
        distance = {"with_distance": True} if dynamic is not None else {}  # no distance: the static-only call
        single_fg, presence, directions, *single_distance = raster(pool["single"], **distance)
        sky = sample_sky_cubemap(pool["sky"], directions)
        bands = {name: _band_masks(pool[name], pool[f"{name}_chunk"], centre)
                 for name in ("base", "own_last") if len(pool[name])}
        fill_fg = torch.zeros_like(single_fg)
        fill_alpha = torch.zeros_like(presence)
        fill_distance = torch.zeros_like(presence)
        for k in range(4):
            for name, masks in bands.items():
                if not bool(masks[k].any()):  # gsplat cannot rasterize an empty layer
                    continue
                fg, alpha, _, *band_distance = raster(pool[name].mask(masks[k]), **distance)
                if band_distance:
                    fill_distance = fill_distance + (1.0 - fill_alpha) * band_distance[0]
                fill_fg = fill_fg + (1.0 - fill_alpha)[..., None] * fg
                fill_alpha = fill_alpha + (1.0 - fill_alpha) * alpha
        if dynamic is not None:
            guard = presence > GUARD_OPACITY
            static = (torch.where(guard[..., None], fill_fg, single_fg), torch.where(guard, fill_alpha, presence),
                      torch.where(guard, fill_distance, single_distance[0]))
            dynamic_fg, dynamic_alpha, _, dynamic_distance = raster(dynamic, with_distance=True)
            fg, alpha = depth_composite(static, (dynamic_fg, dynamic_alpha, dynamic_distance))
            composed = composite_sky_and_affine(fg, alpha, sky, affine)
            return composed, presence + (1.0 - presence) * dynamic_alpha, sky
        fill = composite_sky_and_affine(fill_fg, fill_alpha, sky, affine)
        single = composite_sky_and_affine(single_fg, presence, sky, affine)
        composed = torch.where((presence > GUARD_OPACITY)[..., None], fill, single)
        return composed, presence, sky

    @torch.inference_mode()
    def render(
        self, context: DataAndRenderingBatch, timestamp_us: int, frame_index: int = 0, *, dynamic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Composed RGB (H, W, 3), presence opacity (H, W) and sampled sky (H, W, 3), as ``render_composited_frame``.
        ``dynamic``: with ``dynamic_layers`` at the frame's mid-exposure time, as ``render_composited_frame`` takes
        them (``render_dynamic``)."""
        rendering = unpack_optional(unpack_optional(context.rendering).camera)
        centre = tquat_to_se3_matrix(rendering.poses_tquat_startend[frame_index, 1], unbatch=True)[:3, 3]

        def raster(layer: KelvinStaticLayer, **kwargs):
            fg, alpha, rays, *distance = rasterize_frame(layer, context, frame_index=frame_index, **kwargs)
            return fg, alpha, rays[..., 3:], *distance

        affine = self.affine_matrix[_camera_affine_index(context, frame_index)].float()
        if not dynamic:
            return self.compose(raster, centre, timestamp_us, affine)
        stamps = rendering.timestamps_startend_us_cpu[frame_index]
        midpoint_us = (int(stamps[0]) + int(stamps[1])) // 2
        layers = visible_dynamic_gaussians(self.dynamic_layers or [], midpoint_us)
        moving = KelvinStaticLayer.concatenate(layers) if layers else None  # None: nothing visible at this time
        return self.compose(raster, centre, timestamp_us, affine, dynamic=moving)

    def render_dynamic(
        self, context: DataAndRenderingBatch, timestamp_us: int, frame_index: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``render`` with the dynamic layers (``render_reference_video``'s ``frame_renderer``)."""
        return self.render(context, timestamp_us, frame_index, dynamic=True)

    def save(self, path, T_world: torch.Tensor | None = None) -> None:
        """The chunks and affine as a ``.proximity.pt`` sidecar (``tools/viewer.py``), moved by ``T_world`` (4, 4)
        into the PLY's frame (``export_ply`` and ``export_sky`` apply the rig's ``T_world_base``): positions and
        source origins in float32, the other per-Gaussian fields in float16."""
        T = torch.eye(4) if T_world is None else T_world.detach().cpu().float()

        def pack(layer: KelvinStaticLayer) -> dict:
            layer = layer.rigid_transform(T.to(layer.device()))
            return {name: getattr(layer, name).float() if name in ("positions", "source_origins")
                    else getattr(layer, name).half() for name in _RENDER_FIELDS}
        torch.save({"format_version": 1, "affine_matrix": self.affine_matrix.cpu(),
                    "chunks": [{"base": pack(c.base), "own_last": pack(c.own_last),
                                "sky_cubemap": rotate_sky_cubemap(c.sky_cubemap.float().cpu(), T[:3, :3]),
                                "span_us": c.span_us, "centres": c.centres.float() @ T[:3, :3].T + T[:3, 3]}
                               for c in self.chunks]}, path)

    @classmethod
    def load(cls, path, device: torch.device) -> ProximityRenderer:
        data = torch.load(path, map_location="cpu", weights_only=True)
        def unpack(fields: dict) -> KelvinStaticLayer:
            return KelvinStaticLayer(**{name: value.float() for name, value in fields.items()})
        chunks = [ProximityChunk(base=unpack(c["base"]), own_last=unpack(c["own_last"]), sky_cubemap=c["sky_cubemap"],
                                 span_us=tuple(c["span_us"]), centres=c["centres"]) for c in data["chunks"]]
        return cls(chunks, data["affine_matrix"], device)
