"""PrimitiveMergeConfig.sky_merge_observed / sky_carve pieces (2026-12-22), CPU, synthetic tensors."""
from types import SimpleNamespace

import pytest
import torch

from instant_nurec.config_schema.predict import PrimitiveMergeConfig
from instant_nurec.predict.primitive_merge import KelvinPrimitiveMerge
from instant_nurec.predict.sky_carve import (
    lidar_support,
    open_sky_pixels,
    open_sky_votes,
    sky_carved_static_layers,
    surface_votes,
)
from instant_nurec.primitives.kelvin_primitive import KelvinInstantNuRecPrimitive, KelvinStaticLayer
from instant_nurec.utils.cubemap import build_observed_sky_cubemap_with_mask, soften_cubemap_mask


S = 8


def _prim(colour, mask, observed):
    layer = KelvinStaticLayer(positions=torch.zeros(1, 3), rotations=torch.tensor([[1.0, 0, 0, 0]]),
                              scales=torch.ones(1, 3), densities=torch.ones(1, 1), rgb=torch.zeros(1, 3))
    return KelvinInstantNuRecPrimitive(
        static_layer=layer, dynamic_layers=[], sky_cubemap=torch.full((6, S, S, 3), colour),
        affine_matrix=torch.eye(3, 4)[None], sky_cubemap_mask=mask, sky_cubemap_observed=observed)


def _masks():
    obs_a = torch.zeros(6, S, S, 1)
    obs_a[0, :4] = 1  # chunk a observed the top half of face 0
    obs_b = torch.zeros(6, S, S, 1)
    obs_b[0, 2:6] = 1  # chunk b rows 2-5
    soft_a, soft_b = obs_a.clone(), obs_b.clone()
    soft_a[0, 4:6] = 1  # the feathered band reaches past the observation
    return obs_a, obs_b, soft_a, soft_b


def test_sky_merge_off_is_the_released_rule():
    obs_a, obs_b, soft_a, soft_b = _masks()
    prims = [_prim(0.2, soft_a, obs_a), _prim(0.8, soft_b, obs_b)]
    merged, mask = KelvinPrimitiveMerge(PrimitiveMergeConfig())._merge_sky_cubemaps(prims, None, None)
    wa, wb = soft_a + 0.01, soft_b + 0.01
    assert torch.allclose(merged, (0.2 * wa + 0.8 * wb) / (wa + wb))
    assert torch.equal(mask, torch.maximum(soft_a, soft_b))


def test_sky_merge_observed_averages_only_observers():
    obs_a, obs_b, soft_a, soft_b = _masks()
    prims = [_prim(0.2, soft_a, obs_a), _prim(0.8, soft_b, obs_b)]
    off, _ = KelvinPrimitiveMerge(PrimitiveMergeConfig())._merge_sky_cubemaps(prims, None, None)
    on, mask = KelvinPrimitiveMerge(PrimitiveMergeConfig(sky_merge_observed=True))._merge_sky_cubemaps(prims, None, None)
    assert torch.allclose(on[0, :2], torch.tensor(0.2))  # a only
    assert torch.allclose(on[0, 2:4], torch.tensor(0.5))  # both
    assert torch.allclose(on[0, 4:6], torch.tensor(0.8))  # b only, although a's feathered mask reaches there
    assert torch.equal(on[0, 6:], off[0, 6:]) and torch.equal(on[1:], off[1:])  # nobody observed: released rule
    assert torch.equal(mask, torch.maximum(soft_a, soft_b))  # the exported mask is unchanged


def test_sky_merge_observed_needs_the_masks():
    obs_a, _, soft_a, soft_b = _masks()
    prims = [_prim(0.2, soft_a, obs_a), _prim(0.8, soft_b, None)]
    with pytest.raises(ValueError, match="sky_cubemap_observed"):
        KelvinPrimitiveMerge(PrimitiveMergeConfig(sky_merge_observed=True))._merge_sky_cubemaps(prims, None, None)


def test_build_returns_observed_only_when_asked():
    g = torch.Generator().manual_seed(0)
    dirs = torch.nn.functional.normalize(torch.randn(4, 5, 3, generator=g), dim=-1)
    rgb = torch.rand(4, 5, 3, generator=g)
    sky = torch.rand(4, 5, generator=g) > 0.5
    two = build_observed_sky_cubemap_with_mask(32, dirs, rgb, sky)
    three = build_observed_sky_cubemap_with_mask(32, dirs, rgb, sky, return_observed=True)
    assert len(two) == 2 and len(three) == 3
    assert torch.equal(two[0], three[0]) and torch.equal(two[1], three[1])
    assert torch.allclose(soften_cubemap_mask(three[2] > 0.5), three[1])
    assert int(three[2].sum()) <= int(sky.sum())


def test_rigid_transform_carries_the_observed_mask():
    obs_a, _, soft_a, _ = _masks()
    p = _prim(0.2, soft_a, obs_a).rigid_transform(torch.eye(4))
    assert p.sky_cubemap_observed is not None and p.sky_cubemap_observed.shape == obs_a.shape
    assert torch.allclose(p.sky_cubemap_observed, obs_a, atol=1e-5)


def test_open_sky_pixels_window_and_observed():
    opacity = torch.zeros(7, 7)
    opacity[3, 3] = 0.9  # one opaque pixel
    observed = torch.ones(7, 7)
    observed[0, 0] = 0  # not SKY there
    o1 = open_sky_pixels(opacity, observed, max_opacity=0.1, window_px=1)
    o3 = open_sky_pixels(opacity, observed, max_opacity=0.1, window_px=3)
    assert not o1[3, 3] and o1[2, 2] and not o1[0, 0]
    assert not o3[2, 2] and not o3[4, 4] and o3[1, 1] and o3[5, 5]  # 3x3 around the opaque pixel is not open


def test_open_sky_votes_front_and_bounds():
    def project(d):  # pinhole, f = 10, principal point (5, 5)
        px = d[:, :2] / d[:, 2:3].clamp_min(1e-6) * 10 + 5
        return px, torch.ones(len(d), dtype=torch.bool)

    open_sky = torch.zeros(10, 10, dtype=torch.bool)
    open_sky[5, 5] = True
    pose = torch.eye(4)
    pts = torch.tensor([[0.0, 0.0, 10.0], [0.0, 0.0, -10.0], [100.0, 0.0, 1.0], [0.3, 0.0, 1.0]])
    hit = open_sky_votes(pts, pose, project, open_sky)
    assert hit.tolist() == [True, False, False, False]  # in front on the open pixel; behind; outside; closed pixel


def test_open_sky_votes_min_distance_gate():
    def project(d):  # pinhole, f = 10, principal point (5, 5)
        px = d[:, :2] / d[:, 2:3].clamp_min(1e-6) * 10 + 5
        return px, torch.ones(len(d), dtype=torch.bool)

    open_sky = torch.zeros(10, 10, dtype=torch.bool)
    open_sky[5, 5] = True
    pose = torch.eye(4)
    pose[2, 3] = -50.0  # camera centre at z = -50: the points below sit 60 m and 150 m from it, on the open pixel
    pts = torch.tensor([[0.0, 0.0, 10.0], [0.0, 0.0, 100.0], [0.0, 0.0, -60.0]])
    old = open_sky_votes(pts, pose, project, open_sky)
    assert old.tolist() == [True, True, False]
    assert torch.equal(open_sky_votes(pts, pose, project, open_sky, 0.0), old)  # 0 = the ungated carve
    gated = open_sky_votes(pts, pose, project, open_sky, 80.0)
    assert gated.tolist() == [False, True, False]  # distance from the camera centre, not from the origin
    assert not (gated & ~old).any()  # the gate only removes votes


def test_min_distance_default_is_off():
    assert PrimitiveMergeConfig().sky_carve_min_distance_m == 0.0
    with pytest.raises(ValueError):
        PrimitiveMergeConfig(sky_carve_min_distance_m=-1.0)


def _pinhole(d):  # f = 10, principal point (5, 5)
    px = d[:, :2] / d[:, 2:3].clamp_min(1e-6) * 10 + 5
    return px, torch.ones(len(d), dtype=torch.bool)


def test_surface_votes_need_opacity_and_distance():
    opacity = torch.zeros(10, 10)
    opacity[5, 5], opacity[5, 6] = 0.8, 0.3
    weighted = opacity * 10.0  # the render's surface is 10 m away on those pixels
    pose = torch.eye(4)
    pts = torch.tensor([
        [0.0, 0.0, 10.5],  # (5, 5), 10.5 m: within 10 %
        [0.0, 0.0, 12.0],  # (5, 5), 12 m: too far behind the surface
        [0.0, 0.0, 8.0],  # (5, 5), 8 m: in front of it
        [1.0, 0.0, 10.0],  # (6, 5): opacity 0.3, not a surface
        [0.0, 0.0, -10.0],  # behind the camera
        [0.3, 0.0, 1.0],  # (8, 5): empty pixel
    ])
    hit = surface_votes(pts, pose, _pinhole, opacity, weighted, min_opacity=0.5, rel_tol=0.1)
    assert hit.tolist() == [True, False, False, False, False, False]
    loose = surface_votes(pts, pose, _pinhole, opacity, weighted, min_opacity=0.2, rel_tol=0.1)
    assert loose.tolist() == [True, False, False, True, False, False]  # 0.3 * 10 / 0.3 = 10 m


def _carve_fake(monkeypatch):
    """(kept, calls): ``kept(**kw)`` runs the carve on a two-chunk fake and returns chunk 0's kept positions; ``calls``
    records whether each render asked for the distance. Chunk 1's three frames decide on chunk 0's Gaussians A, B, C:
    frames 0 and 1 are open sky everywhere, frame 2 draws a surface 10 m away on pixel (6, 5). Window 1 px, 2 votes
    drop."""
    import ncore.sensors

    from instant_nurec.predict import coverage_gate, render_preview
    from instant_nurec.utils import cubemap

    h = w = 10
    calls = []

    def fake_rasterize(static, context, *, frame_index=0, with_distance=False):
        calls.append(with_distance)
        opacity = torch.zeros(h, w)
        if context.name == "c1" and frame_index == 2:
            opacity[5, 6] = 0.9
        rays = torch.zeros(h, w, 6)
        rays[..., 5] = 1.0
        out = (torch.zeros(h, w, 3), opacity, rays)
        return (*out, opacity * 10.0) if with_distance else out

    monkeypatch.setattr(render_preview, "rasterize_frame", fake_rasterize)
    monkeypatch.setattr(cubemap, "sample_sky_cubemap", lambda cube, dirs: torch.ones(*dirs.shape[:-1], 1))
    monkeypatch.setattr(coverage_gate, "_pixels", lambda camera, d: _pinhole(d))
    monkeypatch.setattr(ncore.sensors.CameraModel, "from_parameters", staticmethod(lambda *a, **k: None))

    def layer(positions):
        n = len(positions)
        return KelvinStaticLayer(positions=positions, rotations=torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1),
                                 scales=torch.ones(n, 3), densities=torch.ones(n, 1), rgb=torch.zeros(n, 3))

    def prim(positions):
        return KelvinInstantNuRecPrimitive(
            static_layer=layer(positions), dynamic_layers=[], sky_cubemap=torch.zeros(6, S, S, 3),
            affine_matrix=torch.eye(3, 4)[None], sky_cubemap_mask=torch.zeros(6, S, S, 1),
            sky_cubemap_observed=torch.ones(6, S, S, 1))

    identity = torch.tensor([0.0, 0, 0, 0, 0, 0, 1]).repeat(2, 1)  # start, end: [t, q xyzw]

    def context(name):
        camera = SimpleNamespace(b=3, poses_tquat_startend=identity[None].repeat(3, 1, 1),
                                 sensor_model_parameters=[None] * 3)
        return SimpleNamespace(name=name, rendering=SimpleNamespace(camera=camera))

    batch = SimpleNamespace(context=[context("c0"), context("c1")])
    pts = torch.tensor([
        [0.0, 0.0, 10.0],  # A: pixel (5, 5), open in every frame of chunk 1
        [1.0, 0.0, 10.0],  # B: pixel (6, 5), open in frames 0-1, chunk 1 draws it at 10 m in frame 2
        [2.0, 0.0, 20.0],  # C: pixel (6, 5) too, but 20 m away: no surface vote
    ])
    prims = [prim(pts), prim(torch.zeros(1, 3))]
    candidates = [layer(pts), layer(torch.zeros(0, 3))]
    kw = {"max_opacity": 0.1, "window_px": 1, "min_votes": 2}

    def kept(**extra):
        out = sky_carved_static_layers(prims, candidates, batch, [torch.eye(4)] * 2, **kw, **extra)
        return [p.tolist() for p in out[0].positions]

    return kept, calls


def test_surface_votes_keep_what_other_chunks_see(monkeypatch):
    kept, calls = _carve_fake(monkeypatch)
    assert kept() == [] and not any(calls)  # off: today's carve drops all three, with the same renders
    calls.clear()
    assert kept(keep_surface_votes=1) == [[1.0, 0.0, 10.0]] and all(calls)
    assert kept(keep_surface_votes=2) == []  # B has only one surface frame
    assert kept(keep_surface_votes=1, surface_rel_tol=1.5) == [[1.0, 0.0, 10.0], [2.0, 0.0, 20.0]]


def test_surface_vote_defaults_are_off():
    cfg = PrimitiveMergeConfig()
    assert cfg.sky_carve_keep_surface_votes == 0
    with pytest.raises(ValueError):
        PrimitiveMergeConfig(sky_carve_keep_surface_votes=-1)
    with pytest.raises(ValueError):
        PrimitiveMergeConfig(sky_carve_surface_rel_tol=0.0)


def test_lidar_support_counts_within_radius():
    q = torch.tensor([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    pts = torch.tensor([[0.3, 0.0, 0.0], [0.0, -0.6, 0.0], [0.0, 0.0, 1.2], [100.0, 0.0, 0.4]])
    assert lidar_support(q, pts, 0.5).tolist() == [1, 1]
    assert lidar_support(q, pts, 1.0).tolist() == [2, 1]
    assert lidar_support(q, pts, 2.0).tolist() == [3, 1]
    assert lidar_support(q, torch.zeros(0, 3), 1.0).tolist() == [0, 0]
    assert lidar_support(torch.zeros(0, 3), pts, 1.0).tolist() == []


def test_lidar_support_keeps_measured_structure(monkeypatch):
    kept, calls = _carve_fake(monkeypatch)
    near_b = torch.tensor([[1.0, 0.3, 10.0], [1.0, -0.2, 10.1], [50.0, 0.0, 0.0]])  # two returns at B, one far away
    assert kept(lidar_points=near_b) == []  # off by default: the returns are not read
    assert kept(lidar_points=near_b, keep_lidar_points=1) == [[1.0, 0.0, 10.0]] and not any(calls)
    assert kept(lidar_points=near_b, keep_lidar_points=2) == [[1.0, 0.0, 10.0]]
    assert kept(lidar_points=near_b, keep_lidar_points=3) == []
    assert kept(lidar_points=near_b, keep_lidar_points=2, keep_lidar_radius_m=0.25) == []  # one return within 0.25 m
    with pytest.raises(ValueError):
        kept(keep_lidar_points=1)


def test_merge_moves_lidar_into_the_reference_frame(monkeypatch):
    """merge_primitives_and_batch hands the carve the returns in chunk 0's frame: T_world_ref = T_world_base[0]^-1."""
    c, s_ = 0.0, 1.0  # chunk 0's base: 90 degrees about z, at (10, 5, 0)
    T0 = torch.tensor([[c, -s_, 0, 10.0], [s_, c, 0, 5.0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.float64)
    T1 = T0.clone()
    T1[0, 3] += 3.0
    batch = SimpleNamespace(context_rig=[SimpleNamespace(T_world_base=T0), SimpleNamespace(T_world_base=T1)])
    seen = {}

    class Stop(Exception):
        pass

    def capture(self, prims, rig_transforms, batch, own, lidar_points=None):
        seen["points"] = lidar_points
        raise Stop

    monkeypatch.setattr(KelvinPrimitiveMerge, "merge_processed_primitives", capture)
    obs_a, obs_b, soft_a, soft_b = _masks()
    prims = [_prim(0.0, soft_a, obs_a), _prim(1.0, soft_b, obs_b)]
    world = torch.tensor([[10.0, 7.0, 1.0], [11.0, 5.0, 0.0]], dtype=torch.float64)
    with pytest.raises(Stop):
        KelvinPrimitiveMerge(PrimitiveMergeConfig()).merge_primitives_and_batch(prims, batch, lidar_points_world=world)
    assert torch.allclose(seen["points"], torch.tensor([[2.0, 0.0, 1.0], [0.0, -1.0, 0.0]]), atol=1e-6)
    with pytest.raises(Stop):
        KelvinPrimitiveMerge(PrimitiveMergeConfig()).merge_primitives_and_batch(prims, batch)
    assert seen["points"] is None


def test_lidar_keep_defaults_are_off():
    cfg = PrimitiveMergeConfig()
    assert cfg.sky_carve_keep_lidar_points == 0 and cfg.sky_carve_keep_lidar_radius_m == 0.5
    with pytest.raises(ValueError):
        PrimitiveMergeConfig(sky_carve_keep_lidar_points=-1)
    with pytest.raises(ValueError):
        PrimitiveMergeConfig(sky_carve_keep_lidar_radius_m=0.0)
