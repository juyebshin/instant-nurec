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


@dataclass
class _FakeSparseOutput:
    positions: torch.Tensor
    rotations: torch.Tensor
    scales: torch.Tensor
    densities: torch.Tensor
    rgb: torch.Tensor
    semantic_class: torch.Tensor
    normals: torch.Tensor
    source_indices: torch.Tensor
    presence: None = None


def _sparse_core(rgb, *rest):
    """A point-query stand-in: every view of the pass makes one Gaussian per pixel, listed last pixel first, valued
    (view id, views in the pass, pixel); source_indices index the pass's own (V', H, W) pixels."""
    n_views, n_pixels = rgb.shape[1], rgb.shape[2] * rgb.shape[3]
    ids = rgb[0, :, 0, 0, 0]
    rows = [(v, p) for v in range(n_views) for p in reversed(range(n_pixels))]
    value = torch.tensor([[float(ids[v]), float(n_views), float(p)] for v, p in rows])[None]  # (1, N, 3)
    return _FakeSparseOutput(*(value for _ in range(5)), semantic_class=value[..., 0].long(), normals=value,
                             source_indices=torch.tensor([[v * n_pixels + p for v, p in rows]]))


def test_own_last_sparse_takes_each_views_gaussians_from_the_pass_that_ends_at_it():
    # 2 cameras x 3 frames, views stored out of time order, 1 x 2 pixels each
    view_end_us = torch.tensor([300, 100, 200, 100, 300, 200])
    camera = torch.tensor([[0, 0, 0, 1, 1, 1]])
    view_id = torch.arange(6.0)
    model = SimpleNamespace(static_core=_sparse_core, _OWN_LAST_FIELDS=KelvinInferenceModel._OWN_LAST_FIELDS)
    model._own_last_sparse = lambda *args: KelvinInferenceModel._own_last_sparse(model, *args)
    rgb = view_id[None, :, None, None, None].expand(1, 6, 1, 2, 3)
    tensors = (rgb, torch.zeros(1, 6, 4, 4), torch.zeros(1, 6, 2), torch.zeros(1, 6, 1, 2, 6),
               torch.zeros(1, 6, 1, 2), camera)
    rendering = SimpleNamespace(timestamps_startend_us_cpu=torch.stack([view_end_us - 10, view_end_us], -1))
    out = KelvinInferenceModel._own_last_output(model, _sparse_core(*tensors), tensors, rendering)
    ids, n, pixel = out.positions[0].T
    source = out.source_indices[0]
    assert len(source) == 12 and sorted(source.tolist()) == list(range(12))  # every pixel once
    assert torch.equal(source // 2, ids.long())  # mapped to the full pass's views
    assert torch.equal(source % 2, pixel.long())
    # each view comes from the pass of its position p (rank in its camera's time order), which holds 2 (p + 1) views
    views_in_pass = {0: 6.0, 1: 2.0, 2: 4.0, 3: 2.0, 4: 6.0, 5: 4.0}
    assert all(float(k) == views_in_pass[int(v)] for v, k in zip(ids, n, strict=True))
    for name in KelvinInferenceModel._OWN_LAST_FIELDS:
        assert getattr(out, name).shape[:2] == (1, 12)


def test_tag_sources_uses_each_sparse_gaussians_source_pixel():
    # 2 views x 1 x 2 pixels, each pixel's ray origin distinct; the sparse output lists pixels in a shuffled order
    rays = torch.zeros(1, 2, 1, 2, 6)
    rays[..., :3] = torch.arange(12.0).reshape(1, 2, 1, 2, 3)
    source = torch.tensor([[3, 0, 2, 1]])
    value = torch.rand(1, 4, 3)

    def core(*tensors, retain_features=False):
        return SimpleNamespace(
            positions=value, rotations=torch.rand(1, 4, 4), scales=value, densities=torch.ones(1, 4, 1), rgb=value,
            semantic_class=torch.tensor([[0, 3, 0, 0]]), normals=value, source_indices=source, presence=None,
            sky_cubemap=torch.zeros(1, 6, 2, 2, 3), sky_cubemap_mask=torch.zeros(1, 6, 2, 2, 1),
            affine_matrix=torch.zeros(1, 1, 3, 4))

    model = SimpleNamespace(
        motion_source="tracks", include_dynamic=False, static_core=core, _validate_input_shape=lambda rgb: None,
        _extract_tensors=lambda batch: (torch.zeros(1, 2, 1, 2, 3), None, None, rays, None, torch.zeros(1, 2)),
        _semantic_movable_value=lambda: 4, _empty_dynamic_layer=lambda device: None)
    model._compute_motion = lambda *args: KelvinInferenceModel._compute_motion(model, *args)
    batch = SimpleNamespace(rendering=SimpleNamespace(camera=SimpleNamespace()))
    (prim,) = KelvinInferenceModel.reconstruct(model, [batch], tag_sources=True)
    assert torch.equal(prim.static_layer.source_origins, rays.reshape(-1, 6)[source[0], :3])
    (prim,) = KelvinInferenceModel.reconstruct(model, [batch])
    assert prim.static_layer.source_origins is None


def test_depth_composite():
    def flat(rgb, alpha, distance):
        return torch.tensor(rgb).expand(1, 1, 3) * alpha, torch.full((1, 1), alpha), torch.full((1, 1), alpha * distance)

    red, blue = (1.0, 0, 0), (0, 0, 1.0)
    fg, alpha = pr.depth_composite(flat(red, 0.6, 10.0), flat(blue, 0.5, 5.0))  # blue nearer: in front
    assert torch.allclose(fg[0, 0], torch.tensor(blue) * 0.5 + 0.5 * torch.tensor(red) * 0.6)
    assert torch.allclose(alpha, torch.tensor([[0.8]]))
    fg, _ = pr.depth_composite(flat(red, 0.6, 4.0), flat(blue, 0.5, 5.0))  # red nearer
    assert torch.allclose(fg[0, 0], torch.tensor(red) * 0.6 + 0.4 * torch.tensor(blue) * 0.5)
    for a, b in ((flat(red, 0.0, 0.0), flat(blue, 0.5, 5.0)), (flat(blue, 0.5, 5.0), flat(red, 0.0, 0.0))):
        fg, alpha = pr.depth_composite(a, b)  # a transparent layer adds nothing, either way round
        assert torch.allclose(fg[0, 0], torch.tensor(blue) * 0.5) and torch.allclose(alpha, torch.tensor([[0.5]]))


def _dynamic_renderer(monkeypatch, H=1, W=1):
    """The banded test scene of test_render_fills_bands_in_order_and_guards_with_the_owner, rasterised by a fake that
    gives each layer one flat colour, opacity = its first density and distance = its first position's z."""
    calls = []

    def fake_rasterize(layer, context, frame_index=0, with_distance=False):
        calls.append(with_distance)
        a, z = float(layer.densities[0, 0]), float(layer.positions[0, 2])
        out = layer.rgb[0].expand(H, W, 3) * a, torch.full((H, W), a), torch.zeros(H, W, 6)
        return (*out, torch.full((H, W), a * z)) if with_distance else out

    monkeypatch.setattr(pr, "rasterize_frame", fake_rasterize)
    monkeypatch.setattr(pr, "sample_sky_cubemap", lambda sky, dirs: torch.full((H, W, 3), 0.9))
    monkeypatch.setattr(pr, "_camera_affine_index", lambda context, frame_index: 0)
    near = torch.tensor([[0.0, 0.0, 0.5]])
    static = _layer(1, near, 0.8, (1.0, 0.0, 0.0))
    static.positions = torch.tensor([[0.0, 0.0, 10.0]])  # the static surface 10 m out
    chunk = pr.ProximityChunk(base=static, own_last=static.mask(torch.tensor([False])),
                              sky_cubemap=torch.zeros(6, 2, 2, 3), span_us=(0, 1000), centres=torch.zeros(1, 3))
    renderer = pr.ProximityRenderer([chunk], torch.cat([torch.eye(3), torch.zeros(3, 1)], 1)[None],
                                    torch.device("cpu"), dynamic_layers=["layers"])
    renderer._pool_for(0)["single"] = static
    tquat = torch.tensor([[[0.0, 0, 0, 0, 0, 0, 1], [0.0, 0, 0, 0, 0, 0, 1]]])
    camera = SimpleNamespace(poses_tquat_startend=tquat, timestamps_startend_us_cpu=torch.tensor([[100, 300]]))
    return renderer, SimpleNamespace(rendering=SimpleNamespace(camera=camera)), calls


def test_render_dynamic_draws_the_dynamic_layer_by_depth_at_mid_exposure(monkeypatch):
    renderer, context, calls = _dynamic_renderer(monkeypatch)
    asked = []

    def car_at(z):
        def visible(layers, timestamp_us):
            asked.append((layers, timestamp_us))
            car = _layer(1, None, 0.5, (0.0, 0.0, 1.0))
            car.positions = torch.tensor([[0.0, 0.0, z]])
            return [car]
        return visible

    red, blue, sky = torch.tensor([1.0, 0, 0]), torch.tensor([0.0, 0, 1]), 0.9
    static_only, presence, _ = renderer.render(context, 200)
    assert torch.allclose(static_only[0, 0], red * 0.8 + 0.2 * sky) and calls == [False, False]
    monkeypatch.setattr(pr, "visible_dynamic_gaussians", car_at(5.0))  # the car in front of the static surface
    composed, opacity, _ = renderer.render_dynamic(context, 200)
    assert asked == [(["layers"], 200)]  # the renderer's layers at the mid-exposure time, as render_composited_frame
    assert all(calls[2:])  # every raster of the dynamic frame carries the distance
    assert torch.allclose(composed[0, 0], blue * 0.5 + 0.5 * red * 0.8 + 0.1 * sky)
    assert torch.allclose(opacity, presence + (1 - presence) * 0.5)
    monkeypatch.setattr(pr, "visible_dynamic_gaussians", car_at(20.0))  # the car behind it
    composed, _, _ = renderer.render_dynamic(context, 200)
    assert torch.allclose(composed[0, 0], red * 0.8 + 0.2 * blue * 0.5 + 0.1 * sky)
    monkeypatch.setattr(pr, "visible_dynamic_gaussians", lambda layers, t: [])  # nothing visible: static-only frame
    composed, opacity, _ = renderer.render_dynamic(context, 200)
    assert torch.equal(composed, static_only) and torch.equal(opacity, presence)


def test_render_dynamic_below_the_guard_composes_with_the_owner_alone(monkeypatch):
    renderer, context, _ = _dynamic_renderer(monkeypatch)
    owner = _layer(1, None, 0.3, (0.5, 0.5, 0.5))
    owner.positions = torch.tensor([[0.0, 0.0, 10.0]])
    renderer._pool["single"] = owner  # presence 0.3 < GUARD_OPACITY
    car = _layer(1, None, 0.5, (0.0, 0.0, 1.0))
    car.positions = torch.tensor([[0.0, 0.0, 5.0]])
    monkeypatch.setattr(pr, "visible_dynamic_gaussians", lambda layers, t: [car])
    composed, _, _ = renderer.render_dynamic(context, 200)
    fg = torch.tensor([0.0, 0, 1]) * 0.5 + 0.5 * torch.tensor([0.5, 0.5, 0.5]) * 0.3
    assert torch.allclose(composed[0, 0], fg + (1 - (0.5 + 0.3 - 0.15)) * 0.9)


def test_cli_proximity_render_dynamic_flag(monkeypatch, capsys):
    from instant_nurec.cli import main

    for extra in (["--proximity-render-dynamic", "--include-dynamic"],
                  ["--proximity-render-dynamic", "--proximity-render"]):
        with pytest.raises(SystemExit) as exc:
            main(["--ncore-path", "missing.json", "--output-dir", "/tmp/out", "--merge", "--render-video", *extra])
        assert exc.value.code == 2
        assert "--proximity-render-dynamic requires --proximity-render and --include-dynamic" in capsys.readouterr().err


def test_proximity_render_dynamic_config_default_off():
    from instant_nurec.config_schema.predict import PredictConfig

    assert PredictConfig().proximity_render_dynamic is False
    assert PredictConfig(proximity_render=True, include_dynamic=True,
                         proximity_render_dynamic=True).proximity_render_dynamic is True
