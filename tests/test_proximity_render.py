"""CPU tests of the proximity renderer pieces: source_origins on KelvinStaticLayer, own-last copies, band selection
and the guarded band compositing (rasterization is faked; the GPU path is an integration run)."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

import instant_nurec.predict.proximity_render as pr

from instant_nurec.model.inference import KelvinInferenceModel
from instant_nurec.primitives.kelvin_primitive import KelvinStaticLayer


def _layer(n, origins=None, density=0.5, rgb=(0.2, 0.4, 0.6)):
    return KelvinStaticLayer(
        positions=torch.randn(n, 3), rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        scales=torch.ones(n, 3) * 0.1, densities=torch.full((n, 1), density), rgb=torch.tensor([rgb]).repeat(n, 1),
        source_origins=origins,
    )


def test_source_origins_follow_mask_concatenate_and_rigid_transform():
    origins = torch.randn(4, 3)
    layer = _layer(4, origins)
    masked = layer.mask(torch.tensor([True, False, True, True]))
    assert torch.equal(masked.source_origins, origins[[0, 2, 3]])
    both = KelvinStaticLayer.concatenate([layer, masked])
    assert torch.equal(both.source_origins, torch.cat([origins, origins[[0, 2, 3]]]))
    assert KelvinStaticLayer.concatenate([layer, _layer(2)]).source_origins is None  # cannot be filled in
    T = torch.eye(4)
    T[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    T[:3, 3] = torch.tensor([1.0, 2.0, 3.0])
    moved = layer.rigid_transform(T)
    assert torch.allclose(moved.source_origins, origins @ T[:3, :3].T + T[:3, 3])
    # the camera-to-Gaussian offset is rotated with the scene
    assert torch.allclose(moved.positions - moved.source_origins, (layer.positions - origins) @ T[:3, :3].T, atol=1e-6)
    assert layer.voxelize(10.0).source_origins is None


@dataclass
class _FakeOutput:
    positions: torch.Tensor
    rotations: torch.Tensor
    scales: torch.Tensor
    densities: torch.Tensor
    rgb: torch.Tensor
    semantic_class: torch.Tensor
    normals: torch.Tensor
    source_indices: None = None
    presence: torch.Tensor | None = None


def test_own_last_takes_each_view_from_the_pass_that_ends_at_it():
    # 2 cameras x 3 frames, views stored out of time order; each fake pass writes (view id, views in the pass)
    view_end_us = torch.tensor([300, 100, 200, 100, 300, 200])
    camera = torch.tensor([[0, 0, 0, 1, 1, 1]])
    view_id = torch.arange(6.0)

    def core(rgb, *rest):
        ids, n = rgb[0, :, 0, 0, 0], rgb.shape[1]
        value = torch.stack([ids, torch.full_like(ids, n)], -1)[None, :, None, None, :]  # (1, V', 1, 1, 2)
        return _FakeOutput(*(value for _ in range(7)))

    model = SimpleNamespace(static_core=core, _OWN_LAST_FIELDS=KelvinInferenceModel._OWN_LAST_FIELDS)
    rgb = view_id[None, :, None, None, None].expand(1, 6, 1, 1, 3)
    tensors = (rgb, torch.zeros(1, 6, 4, 4), torch.zeros(1, 6, 2), torch.zeros(1, 6, 1, 1, 6), torch.zeros(1, 6, 1, 1),
               camera)
    rendering = SimpleNamespace(timestamps_startend_us_cpu=torch.stack([view_end_us - 10, view_end_us], -1))
    full = core(*tensors)
    out = KelvinInferenceModel._own_last_output(model, full, tensors, rendering)
    ids, n = out.positions[0, :, 0, 0, 0], out.positions[0, :, 0, 0, 1]
    assert torch.equal(ids, view_id)  # every view keeps its own pixels
    # position = rank in its camera's time order; the pass for position p holds 2 * (p + 1) views (p = 2: full pass)
    assert n.tolist() == [6.0, 2.0, 4.0, 2.0, 6.0, 4.0]
    assert all(torch.equal(getattr(out, f), out.positions) for f in KelvinInferenceModel._OWN_LAST_FIELDS)
    assert out.presence is None

    # a presence-split head's presence is taken from the same passes
    def split_core(*args):
        out = core(*args)
        out.presence = out.positions
        return out

    model.static_core = split_core
    out = KelvinInferenceModel._own_last_output(model, split_core(*tensors), tensors, rendering)
    assert torch.equal(out.presence, out.positions) and out.presence[0, :, 0, 0, 1].tolist() == n.tolist()


def test_band_masks():
    origins = torch.tensor([[0.0, 0, 1], [0, 0, 2], [0, 0, 2.2], [0, 0, 4], [0, 0, 10], [0, 0, 30]])
    chunk = torch.tensor([0, 0, 1, 0, 1, 1])
    masks = pr._band_masks(_layer(6, origins), chunk, torch.zeros(3))
    # nearest source at 1 m (chunk 0): nearest band <= 2.5 m split by that chunk; mid <= 5 m; far <= 20 m; 30 m dropped
    assert [m.nonzero().flatten().tolist() for m in masks] == [[0, 1], [2], [3], [4]]


def test_owner_and_candidates():
    def chunk(span, x):
        return pr.ProximityChunk(base=_layer(1, torch.zeros(1, 3)), own_last=_layer(1, torch.zeros(1, 3)),
                                 sky_cubemap=torch.zeros(6, 2, 2, 3), span_us=span,
                                 centres=torch.tensor([[x, 0.0, 0.0], [x + 10.0, 0.0, 0.0]]))
    renderer = pr.ProximityRenderer([chunk((0, 100), 0.0), chunk((200, 300), 40.0), chunk((400, 500), 80.0)],
                                    torch.zeros(1, 3, 4), torch.device("cpu"))
    assert [renderer.owner(t) for t in (50, 120, 190, 350, 900)] == [0, 0, 1, 1, 2]
    assert renderer.candidates(0) == [0, 1]  # 30 m apart <= 20 + 15; chunk 2 is 70 m away
    assert renderer.candidates(1) == [0, 1, 2]


def test_render_fills_bands_in_order_and_guards_with_the_owner(monkeypatch):
    H = W = 2

    def fake_rasterize(layer, context, frame_index=0):  # one flat colour per layer, opacity = its first density
        a = float(layer.densities[0, 0])
        return layer.rgb[0].expand(H, W, 3) * a, torch.full((H, W), a), torch.zeros(H, W, 6)

    monkeypatch.setattr(pr, "rasterize_frame", fake_rasterize)
    monkeypatch.setattr(pr, "sample_sky_cubemap", lambda sky, dirs: torch.full((H, W, 3), 0.9))
    monkeypatch.setattr(pr, "_camera_affine_index", lambda context, frame_index: 0)
    near = torch.tensor([[0.0, 0.0, 0.5]])
    far = torch.tensor([[0.0, 0.0, 15.0]])
    base = KelvinStaticLayer.concatenate([_layer(1, near, 0.5, (1.0, 0.0, 0.0)), _layer(1, far, 0.5, (0.0, 1.0, 0.0))])
    own = _layer(1, near, 0.8, (0.0, 0.0, 1.0))
    single_density = 0.7

    def chunk():
        return pr.ProximityChunk(base=base, own_last=own, sky_cubemap=torch.zeros(6, 2, 2, 3), span_us=(0, 10),
                                 centres=torch.zeros(1, 3))
    renderer = pr.ProximityRenderer([chunk()], torch.cat([torch.eye(3), torch.zeros(3, 1)], 1)[None],
                                    torch.device("cpu"))
    renderer._pool_for(0)["single"] = _layer(1, near, single_density, (0.5, 0.5, 0.5))
    tquat = torch.tensor([[[0.0, 0, 0, 0, 0, 0, 1], [0.0, 0, 0, 0, 0, 0, 1]]])
    context = SimpleNamespace(rendering=SimpleNamespace(camera=SimpleNamespace(poses_tquat_startend=tquat)))
    composed, presence, _ = renderer.render(context, 5)
    # nearest band: base red (0.5), then own-last blue fills 0.5 of the rest; far band: base green; then the sky
    expected = torch.tensor([1.0, 0, 0]) * 0.5
    alpha = 0.5
    for rgb, a in ((torch.tensor([0.0, 0, 1]), 0.8), (torch.tensor([0.0, 1, 0]), 0.5)):
        expected = expected + (1 - alpha) * rgb * a
        alpha = alpha + (1 - alpha) * a
    expected = expected + (1 - alpha) * 0.9
    assert torch.allclose(composed[0, 0], expected.clamp(0, 1))
    assert torch.allclose(presence, torch.full((H, W), single_density))
    # below the guard opacity the owner chunk alone is drawn
    renderer._pool["single"] = _layer(1, near, 0.3, (0.5, 0.5, 0.5))
    composed, _, _ = renderer.render(context, 5)
    assert torch.allclose(composed[0, 0], torch.tensor([0.5, 0.5, 0.5]) * 0.3 + 0.7 * 0.9)


if __name__ == "__main__":
    pytest.main([__file__, "-q"])


def test_sidecar_round_trip(tmp_path):
    chunk = pr.ProximityChunk(base=_layer(4, torch.randn(4, 3)), own_last=_layer(4, torch.randn(4, 3)),
                              sky_cubemap=torch.rand(6, 2, 2, 3), span_us=(10, 20), centres=torch.randn(2, 3))
    affine = torch.rand(3, 3, 4)
    pr.ProximityRenderer([chunk], affine, torch.device("cpu")).save(tmp_path / "s.proximity.pt")
    back = pr.ProximityRenderer.load(tmp_path / "s.proximity.pt", torch.device("cpu"))
    (c,) = back.chunks
    assert c.span_us == (10, 20) and torch.equal(c.centres, chunk.centres)
    assert torch.equal(c.base.positions, chunk.base.positions)  # float32 kept
    assert torch.equal(c.own_last.source_origins, chunk.own_last.source_origins)
    assert torch.allclose(c.base.rgb, chunk.base.rgb, atol=1e-3)  # float16
    assert torch.equal(back.affine_matrix, affine)


def test_sidecar_moves_into_the_ply_frame(tmp_path):
    from instant_nurec.utils.cubemap import sample_sky_cubemap

    T = torch.eye(4)
    T[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 90 deg about z
    T[:3, 3] = torch.tensor([1.0, 2.0, 3.0])
    sky = torch.rand(6, 8, 8, 3)
    chunk = pr.ProximityChunk(base=_layer(4, torch.randn(4, 3)), own_last=_layer(4, torch.randn(4, 3)),
                              sky_cubemap=sky, span_us=(10, 20), centres=torch.randn(2, 3))
    pr.ProximityRenderer([chunk], torch.rand(3, 3, 4), torch.device("cpu")).save(tmp_path / "s.proximity.pt", T)
    (c,) = pr.ProximityRenderer.load(tmp_path / "s.proximity.pt", torch.device("cpu")).chunks
    R, t = T[:3, :3], T[:3, 3]
    assert torch.allclose(c.base.positions, chunk.base.positions @ R.T + t, atol=1e-5)
    assert torch.allclose(c.own_last.source_origins, chunk.own_last.source_origins @ R.T + t, atol=1e-5)
    assert torch.allclose(c.centres, chunk.centres @ R.T + t, atol=1e-5)
    dirs = torch.nn.functional.normalize(torch.randn(64, 3), dim=-1)
    assert torch.allclose(sample_sky_cubemap(c.sky_cubemap, dirs @ R.T), sample_sky_cubemap(sky, dirs), atol=1e-4)
