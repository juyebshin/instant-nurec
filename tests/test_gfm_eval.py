# SPDX-License-Identifier: Apache-2.0
"""G-05b scorers (tools/gfm/eval): pooled-confusion mIoU, PLY world <-> nuScenes global, the point vote, the Occ3D
voxeliser, the frame-sanity height. Synthetic data, CPU only; nothing here needs nuScenes, a GPU or gsplat."""

from __future__ import annotations

import json

import numpy as np
import pytest

from scipy.spatial.transform import Rotation

from tools.gfm import cameras as C
from tools.gfm.eval import e_occ, frame_sanity, metrics, verdict
from tools.gfm.eval import nusc_io as N
from tools.gfm.eval import vote as V


# --- pooled-confusion mIoU ----------------------------------------------------------------------------------------


def test_pooled_miou_sums_confusions_before_iou():
    """Pooling is a sum of confusions: a scene with many points outweighs a scene with few (not a mean of mIoUs)."""
    big = np.zeros((16, 18), np.int64)
    big[0, 0], big[0, metrics.COL_UNCOVERED] = 900, 100  # class 0: IoU 90
    small = np.zeros((16, 18), np.int64)
    small[0, 0], small[0, metrics.COL_UNCOVERED] = 1, 9  # class 0: IoU 10
    assert metrics.miou(big + small) == pytest.approx(100.0 * 901 / 1010)
    assert metrics.miou(big + small) != pytest.approx((90.0 + 10.0) / 2)


def test_general_confusion_shape_for_econ_and_eocc():
    """per_class_iou follows the matrix's own class count (E-con: 28 x 29)."""
    conf = np.zeros((28, 29), np.int64)
    conf[3, 3], conf[3, 28] = 6, 2  # class 3: TP 6, FN 2 (unknown)
    conf[5, 3] = 2  # class 5 pixels predicted class 3: FP for 3, FN for 5
    iou = metrics.per_class_iou(conf)
    assert iou.shape == (28,)
    assert iou[3] == pytest.approx(100.0 * 6 / (6 + 2 + 2))
    assert iou[5] == pytest.approx(0.0)
    assert metrics.miou(conf) == pytest.approx((100.0 * 6 / 10 + 0.0) / 2)
    assert metrics.coverage(conf) == pytest.approx(100.0 * 8 / 10)


# --- PLY world <-> nuScenes global --------------------------------------------------------------------------------


def _record(yaw_deg: float, trans) -> dict:
    x, y, z, w = Rotation.from_euler("z", yaw_deg, degrees=True).as_quat()
    return {"rotation": [w, x, y, z], "translation": list(trans)}  # nuScenes order: wxyz


def test_pose_matrix_uses_wxyz_and_maps_lidar_to_global_to_ply():
    ego = N.pose_matrix(_record(90.0, [1000.0, 2000.0, 0.5]))
    calib = N.pose_matrix(_record(0.0, [1.0, 0.0, 1.8]))  # lidar 1 m ahead of the ego origin, 1.8 m up
    T_lidar_global = ego @ calib
    np.testing.assert_allclose(ego[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)  # yaw 90: x axis -> y axis
    p_lidar = np.array([[10.0, 0.0, 0.0]])
    p_global = p_lidar @ T_lidar_global[:3, :3].T + T_lidar_global[:3, 3]
    # lidar origin: ego + R (1, 0, 1.8) = (1000, 2001, 2.3); 10 m ahead in the lidar frame = +10 along the ego's heading (+y)
    np.testing.assert_allclose(p_global, [[1000.0, 2011.0, 2.3]], atol=1e-9)
    world_origin = np.array([1000.0, 2000.0, 0.0])
    ply = p_global - world_origin  # PLY world = global - world_origin
    np.testing.assert_allclose(ply, [[0.0, 11.0, 2.3]], atol=1e-9)
    np.testing.assert_allclose(ply + world_origin, p_global)


def _index() -> dict:
    T = np.stack([np.eye(4), np.eye(4)])
    T[0, :3, 3] = [500.0, 800.0, 0.0]
    T[1, :3, 3] = [510.0, 800.0, 0.0]  # 10 m in x over the second
    T[1, :3, :3] = Rotation.from_euler("z", 0.0).as_matrix()
    # camera looks along ego +x (OpenCV z = ego x, x = -ego y, y = -ego z)
    R_cam_ego = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float).T
    T_cam_ego = np.eye(4)
    T_cam_ego[:3, :3] = R_cam_ego
    T_cam_ego[:3, 3] = [1.5, 0.0, 1.5]
    cams = {c: {"K": np.array([[100.0, 0, 160], [0, 100, 90], [0, 0, 1]]), "wh": (320, 180), "T_cam_ego": T_cam_ego}
            for c in N.CAMERAS}
    return {"rig": {"timestamps_us": np.array([0, 1_000_000]), "T_ego_world": T}, "cameras": cams,
            "_world_origin": T[0, :3, 3].copy()}


def test_native_c2w_is_ego_pose_times_extrinsics_minus_world_origin():
    index = _index()
    c2w = C.native_c2w(index, "CAM_FRONT", 500_000)  # halfway: ego at x = 505 (index world), 5 in the PLY world
    np.testing.assert_allclose(c2w[:3, 3], [5.0 + 1.5, 0.0, 1.5], atol=1e-9)
    # a point 20 m ahead of the camera on its axis projects to the principal point with depth 20
    uv, z = N.project(np.array([[5.0 + 1.5 + 20.0, 0.0, 1.5]]), c2w, index["cameras"]["CAM_FRONT"]["K"])
    np.testing.assert_allclose(uv, [[160.0, 90.0]], atol=1e-9)
    np.testing.assert_allclose(z, [20.0], atol=1e-9)


def test_frustum_scope_range_image_and_earliest_camera():
    index = _index()
    cams = [{"c2w": C.native_c2w(index, c, t), "K": index["cameras"][c]["K"], "wh": index["cameras"][c]["wh"], "t_us": t}
            for c, t in (("CAM_FRONT", 300_000), ("CAM_FRONT_LEFT", 100_000))]  # identical views, different times
    pts = np.array([
        [5.0 + 1.5 + 20.0, 0.0, 1.5],   # in view, 20 m
        [5.0 + 1.5 - 5.0, 0.0, 1.5],    # behind the camera
        [5.0 + 1.5 + 20.0, 60.0, 1.5],  # far outside the image
        [5.0 + 1.5 + 60.0, 0.0, 1.5],   # in view but 60 m
        [5.0 + 1.5 + 20.0, 2.0, 1.5],   # left of the axis: pixel x = 160 - 100 * 2 / 20 = 150, inside
    ])
    rng = np.array([20.0, 5.0, 61.0, 60.0, 20.1])
    idx, t = N.frustum_scope(pts, rng, cams)
    assert idx.tolist() == [0, 4]
    assert t.tolist() == [100_000, 100_000]  # the earliest-firing camera that contains the point


def test_class_matrix_drops_ignore_mass_and_maps_lists():
    M, eval_classes = N.class_matrix(N.CLASS_DIR / "map_nuscenes_lidarseg.yaml")
    names = [c["name"] for c in __import__("yaml").safe_load((N.CLASS_DIR / "class_list_v0.yaml").read_text())["classes"]]
    assert M.shape == (28, 16)
    assert M[names.index("road"), eval_classes.index("driveable_surface")] == 1
    assert M[names.index("animal")].sum() == 0 and M[names.index("sky")].sum() == 0  # ignore: mass dropped
    Mo, occ_classes = N.class_matrix(N.CLASS_DIR / "map_occ3d.yaml")
    assert Mo.shape == (28, 18) and Mo[names.index("sky"), occ_classes.index("free")] == 1


# --- the point vote -----------------------------------------------------------------------------------------------


def _onehot_labels(classes: list, known: list | None = None, n_eval: int = 3):
    """labels(idx) for a source whose Gaussian i is purely class ``classes[i]`` (-1: no class mass at all)."""
    P = np.zeros((len(classes), n_eval), np.float32)
    for i, c in enumerate(classes):
        if c >= 0:
            P[i, c] = 1.0
    kn = np.ones(len(classes), bool) if known is None else np.asarray(known, bool)
    return lambda idx: (P[idx], kn[idx])


def _source(pos, classes, opacity=1.0, scale=1.0, known=None, quats=None):
    n = len(pos)
    q = np.tile([1.0, 0, 0, 0], (n, 1)) if quats is None else np.asarray(quats, float)
    return V.Source(positions=np.asarray(pos, float), quats=q, scales=np.full((n, 3), scale, float),
                    opacities=np.full(n, opacity, float), labels=_onehot_labels(classes, known))


def test_vote_weights_by_opacity_times_kernel():
    # two Gaussians 0.1 m from the point on opposite sides: class 0 is closer (kernel higher) but class 1 is more opaque
    src = V.Source(positions=np.array([[0.05, 0, 0], [-0.1, 0, 0]]), quats=np.tile([1.0, 0, 0, 0], (2, 1)),
                   scales=np.full((2, 3), 0.1), opacities=np.array([0.5, 0.9]), labels=_onehot_labels([0, 1]))
    w0 = 0.5 * np.exp(-0.5 * (0.05 / 0.1) ** 2)
    w1 = 0.9 * np.exp(-0.5 * (0.1 / 0.1) ** 2)
    assert w0 < w1  # 0.441 < 0.546: the farther but more opaque Gaussian wins
    assert V.vote(np.zeros((1, 3)), [src], 3).tolist() == [1]


def test_vote_sums_mass_over_gaussians_and_uses_the_rotated_covariance():
    # three weak class-1 Gaussians outvote one strong class-0 Gaussian
    src = _source([[0.0, 0, 0], [0.01, 0, 0], [0.0, 0.01, 0], [0.0, 0, 0.01]], [0, 1, 1, 1], scale=0.2)
    src.opacities[:] = [0.9, 0.4, 0.4, 0.4]
    assert V.vote(np.zeros((1, 3)), [src], 3).tolist() == [1]
    # an elongated Gaussian (sx = 1, sy = 0.01) rotated 90 degrees about z covers a point on the y axis
    q = Rotation.from_euler("z", 90.0, degrees=True).as_quat()
    wxyz = [q[3], q[0], q[1], q[2]]
    k = V.kernel(np.array([[0.0, 0.25, 0.0]]), np.zeros((1, 3)), np.array([wxyz]), np.array([[1.0, 0.01, 1.0]]))
    assert k[0] == pytest.approx(np.exp(-0.5 * (0.25 / 1.0) ** 2))
    k_unrotated = V.kernel(np.array([[0.0, 0.25, 0.0]]), np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]]),
                           np.array([[1.0, 0.01, 1.0]]))
    assert k_unrotated[0] < 1e-100


def test_vote_unknown_covered_uncovered_and_fallback():
    # point A: only an unknown Gaussian at 0.1 m                         -> 254 (covered but unknown)
    # point B: unknown at 0.1 m and a known class-2 Gaussian at 0.7 m   -> fallback label 2
    # point C: nothing within 1 m                                        -> 255
    # point D: known Gaussian whose class mass is all dropped at 0.1 m   -> 254
    # point E: only a known class-1 Gaussian at 0.9 m                    -> fallback label 1
    # point F: only an unknown Gaussian at 0.5 m (no vote, no known)     -> 254 (a Gaussian within 1 m)
    A, B, C_, D, E, F = (np.array([x, 0.0, 0.0]) for x in (0, 100, 200, 300, 400, 500))
    pos = [A + [0.1, 0, 0], B + [0.1, 0, 0], B + [0.7, 0, 0], D + [0.1, 0, 0], E + [0.9, 0, 0], F + [0.5, 0, 0]]
    classes = [0, 0, 2, -1, 1, 0]
    known = [False, False, True, True, True, False]
    src = _source(pos, classes, scale=0.3, known=known)
    pred = V.vote(np.stack([A, B, C_, D, E, F]), [src], 3)
    assert pred.tolist() == [V.UNKNOWN, 2, V.UNCOVERED, V.UNKNOWN, 1, V.UNKNOWN]


def test_vote_without_fallback_reads_only_within_r_vote():
    # same layout as above, plan v1 readout (r_fallback=None): no label comes from beyond r_vote
    # A: unknown at 0.1 m -> 254; B: unknown at 0.1 m, known at 0.7 m -> 254 (was 2); C: nothing -> 255;
    # D: known, mass dropped -> 254; E: known at 0.9 m only -> 255 (was 1); F: unknown at 0.5 m only -> 255 (was 254)
    A, B, C_, D, E, F = (np.array([x, 0.0, 0.0]) for x in (0, 100, 200, 300, 400, 500))
    pos = [A + [0.1, 0, 0], B + [0.1, 0, 0], B + [0.7, 0, 0], D + [0.1, 0, 0], E + [0.9, 0, 0], F + [0.5, 0, 0]]
    src = _source(pos, [0, 0, 2, -1, 1, 0], scale=0.3, known=[False, False, True, True, True, False])
    pred = V.vote(np.stack([A, B, C_, D, E, F]), [src], 3, r_vote=0.3, r_fallback=None)
    assert pred.tolist() == [V.UNKNOWN, V.UNKNOWN, V.UNCOVERED, V.UNKNOWN, V.UNCOVERED, V.UNCOVERED]
    # a smaller radius drops the 0.1 m Gaussian of A only when it is outside: 0.05 m -> 255
    assert V.vote(A[None], [src], 3, r_vote=0.05, r_fallback=None).tolist() == [V.UNCOVERED]


def test_vote_nearest_known_in_fallback_and_multiple_sources():
    # fallback: the nearest known Gaussian decides (0.8 m class 1 loses to 0.6 m class 2)
    src_static = _source([[0.8, 0, 0], [0.0, 0.6, 0]], [1, 2], scale=0.3)
    assert V.vote(np.zeros((1, 3)), [src_static], 3).tolist() == [2]
    # votes of several sources add up: static class 0 (w ~ 0.5) vs a dynamic class 1 with a higher weight
    static = _source([[0.0, 0, 0]], [0], opacity=0.5, scale=0.3)
    dynamic = _source([[0.0, 0, 0]], [1], opacity=0.9, scale=0.3)
    assert V.vote(np.zeros((1, 3)), [static, dynamic], 3).tolist() == [1]


def test_vote_chunking_is_invariant(monkeypatch):
    rng = np.random.default_rng(0)
    pos = rng.uniform(-3, 3, (200, 3))
    src = _source(pos, rng.integers(0, 3, 200).tolist(), opacity=0.8, scale=0.3)
    pts = rng.uniform(-3, 3, (50, 3))
    ref = V.vote(pts, [src], 3)
    monkeypatch.setattr(V, "CHUNK", 7)
    np.testing.assert_array_equal(V.vote(pts, [src], 3), ref)


def test_hist_to_eval_known_threshold_and_ignore_mass():
    M = np.zeros((3, 2), np.float32)
    M[0, 0] = M[1, 1] = 1.0  # list class 2 is ignore (zero row)
    H = np.zeros((3, 32), np.float32)
    H[0, 0], H[0, 1] = 3.0, 1.0   # known, p = (0.75, 0.25)
    H[1, 2] = 4.0                 # known, all mass on the ignore class
    H[2, 0] = 0.5                 # weight 0.5 < tau_w = 1: unknown
    p, known = V.hist_to_eval(H, 3, M, 1.0)
    assert known.tolist() == [True, True, False]
    np.testing.assert_allclose(p[0], [0.75, 0.25])
    assert p[1].sum() == 0  # nothing left: the point vote makes it 254


# --- Occ3D voxeliser ----------------------------------------------------------------------------------------------


def test_voxelize_grid_layout_labels_and_free():
    # voxel (i, j, k) = floor((x + 40) / 0.4), floor((y + 40) / 0.4), floor((z + 1) / 0.4)
    centres = np.array([[0.1, 0.1, 0.0],      # voxel (100, 100, 2)
                        [0.15, 0.2, 0.1],     # same voxel
                        [-39.9, 39.9, 5.3],   # voxel (0, 199, 15)
                        [50.0, 0.0, 0.0],     # outside the grid
                        [10.0, 10.0, 1.0]])   # unknown-only voxel (125, 125, 5)
    probs = np.zeros((5, e_occ.N_GT))
    probs[0, 4] = probs[1, 8] = probs[2, 17] = 1.0  # car (w 0.3), traffic_cone (w 0.9), free (w 1)
    weights = np.array([0.3, 0.9, 1.0, 1.0, 1.0])
    known = np.array([True, True, True, True, False])
    label, occupied = e_occ.voxelize(centres, weights, probs, known)
    assert label.shape == occupied.shape == (200, 200, 16)
    assert label[100, 100, 2] == 8 and occupied[100, 100, 2]  # the heavier vote wins
    assert label[0, 199, 15] == e_occ.FREE and occupied[0, 199, 15]  # occupied, labelled sky -> free
    assert label[125, 125, 5] == e_occ.UNKNOWN_COL and occupied[125, 125, 5]  # unknown centre: occupied, no label
    assert occupied.sum() == 3
    assert (label[~occupied] == e_occ.FREE).all()


def test_score_voxels_geometry_and_confusion_on_mask():
    gt = np.full(e_occ.SHAPE, e_occ.FREE, np.uint8)
    gt[0, 0, 0] = 4
    gt[1, 0, 0] = 4
    gt[2, 0, 0] = 11
    mask = np.zeros(e_occ.SHAPE, np.uint8)
    mask[:4, 0, 0] = 1  # three object voxels and one free voxel are evaluated; the rest is masked out
    label = np.full(e_occ.SHAPE, e_occ.FREE, np.int16)
    occupied = np.zeros(e_occ.SHAPE, bool)
    label[0, 0, 0], occupied[0, 0, 0] = 4, True                    # hit
    label[2, 0, 0], occupied[2, 0, 0] = e_occ.UNKNOWN_COL, True    # occupied, unknown label: geometry TP, semantic miss
    label[3, 0, 0], occupied[3, 0, 0] = 4, True                    # false positive on a free voxel
    label[9, 9, 9], occupied[9, 9, 9] = 4, True                    # outside the mask: ignored
    conf, geo = e_occ.score_voxels(label, occupied, gt, mask)
    assert geo == {"tp": 2, "fp": 1, "fn": 1}
    assert conf.sum() == 4 and conf[4, 4] == 1 and conf[4, e_occ.FREE] == 1 and conf[11, e_occ.UNKNOWN_COL] == 1
    assert conf[e_occ.FREE, 4] == 1
    # class 4: TP 1, FN 1, FP 1 -> 33.3; class 11: TP 0, FN 1 (unknown) -> 0; free: TP 0, FN 0 present -> 0
    assert e_occ.miou(conf) == pytest.approx((100.0 / 3 + 0.0) / 2)


# --- frame sanity -------------------------------------------------------------------------------------------------


def test_signed_heights_over_a_tilted_ground():
    rng = np.random.default_rng(1)
    gx, gy = np.meshgrid(np.arange(0, 10, 0.05), np.arange(0, 10, 0.05))
    ground = np.stack([gx.ravel(), gy.ravel(), 0.01 * gx.ravel()], -1)  # 1 % slope in x
    gauss = np.stack([rng.uniform(1, 9, 50), rng.uniform(1, 9, 50), np.zeros(50)], -1)
    gauss[:, 2] = 0.01 * gauss[:, 0] + 0.15  # 0.15 m above the surface
    h, ok = frame_sanity.signed_heights(gauss, ground, 0.2, 3)
    assert ok.all()
    np.testing.assert_allclose(np.median(h), 0.15, atol=0.01)
    far = np.array([[50.0, 50.0, 0.0]])  # no ground within 0.2 m: not counted
    assert not frame_sanity.signed_heights(far, ground, 0.2, 3)[1].any()


# --- verdict arm directory written by e_sem ------------------------------------------------------------------------


def test_e_sem_directory_format_is_read_by_verdict(tmp_path):
    from tools.gfm.eval import e_sem

    def record(arm, scene, tp):
        conf = np.zeros((16, 18), np.int64)
        conf[0, 0], conf[0, metrics.COL_UNCOVERED] = tp, 100 - tp
        return {"arm": arm, "scene": scene, "cache_hash": "h", "frames": [[scene, "CAM_FRONT", "1000"]],
                "confusion": conf.tolist(), "range_bins": {"0-10": conf.tolist()}}

    for arm, tp in (("b3", 90), ("b1", 80)):
        d = tmp_path / arm / "e_sem"
        d.mkdir(parents=True)
        for scene in ("scene-0001", "scene-0925"):
            (d / f"{scene}.json").write_text(json.dumps(record(arm, scene, tp)))
    a, b = verdict.load_arm(tmp_path / "b3" / "e_sem"), verdict.load_arm(tmp_path / "b1" / "e_sem")
    assert (a.name, b.name) == ("b3", "b1")
    res = verdict.run_verdict(a, b, n_resamples=100)
    assert res["binding"]["d_point"] == pytest.approx(10.0) and res["strata"]["failing"]["scenes"] == ["scene-0925"]
    summary = e_sem.summarize_arm([record("b3", s, 90) for s in ("scene-0001", "scene-0925")])
    assert summary["failing_stratum"]["scenes"] == ["scene-0925"] and summary["all"]["miou"] == pytest.approx(90.0)


def test_precision_form_equals_the_rotated_covariance_kernel():
    rng = np.random.default_rng(2)
    q = Rotation.random(20, random_state=3).as_quat()
    quats = np.stack([q[:, 3], q[:, 0], q[:, 1], q[:, 2]], -1)
    scales = rng.uniform(0.05, 0.5, (20, 3))
    mu = rng.normal(size=(20, 3))
    pts = mu + rng.normal(scale=0.15, size=(20, 3))
    np.testing.assert_allclose(V.kernel_precision(pts - mu, V.precision6(quats, scales)),
                               V.kernel(pts, mu, quats, scales), rtol=2e-5)


def test_precompute_eval_labels_matches_rowwise_hist_to_eval():
    rng = np.random.default_rng(4)
    H = rng.uniform(0, 3, (50, 32)).astype(np.float32)
    H[::7] = 0.0  # never seen: unknown
    M = np.zeros((28, 16), np.float32)
    M[np.arange(27), rng.integers(0, 16, 27)] = 1.0  # class 27 ignored
    p, known = V.precompute_eval_labels(H, 28, M, 1.0, chunk=16)
    p_ref, known_ref = V.hist_to_eval(H, 28, M, 1.0)
    np.testing.assert_allclose(p.astype(np.float32), p_ref, atol=1e-3)
    np.testing.assert_array_equal(known, known_ref)
    assert not known[::7].any()


def test_arm_names_carry_file_pass_and_tau_and_args_parse():
    import argparse

    assert N.arm_name() == "b3-own-tau1"
    assert N.arm_name("a4.npz", "own", 1.0) == "a4-own-tau1"
    assert N.arm_name("b3.npz", "all", 1.0) == "b3-all-tau1"
    assert N.arm_name("b3.npz", "own", 0.25) == "b3-own-tau0.25"
    ap = argparse.ArgumentParser()
    N.add_hist_args(ap)
    a = ap.parse_args([])
    assert (a.hist, a.tau_w, a.hist_file, a.arm) == ("own", 1.0, "b3.npz", None)
    a = ap.parse_args(["--hist", "all", "--tau-w", "4", "--b3-file", "a4.npz"])
    assert (a.hist, a.tau_w, a.hist_file) == ("all", 4.0, "a4.npz")


def test_vote_pair_budget_grouping_is_invariant(monkeypatch):
    rng = np.random.default_rng(5)
    pos = rng.uniform(-2, 2, (300, 3))
    known = (rng.uniform(size=300) > 0.4).tolist()
    src = _source(pos, rng.integers(0, 3, 300).tolist(), opacity=0.8, scale=0.2, known=known)
    pts = rng.uniform(-3, 3, (60, 3))
    ref = V.vote(pts, [src], 3)
    assert {V.UNKNOWN, V.UNCOVERED} & set(ref.tolist())  # the fallback paths are exercised too
    monkeypatch.setattr(V, "MAX_PAIRS", 50)
    np.testing.assert_array_equal(V.vote(pts, [src], 3), ref)
    assert max(len(g) for g in V._split(pts, [src], 1.0)) < len(pts)


# --- torch (GPU in production) vote against the numpy reference ----------------------------------------------------


def _torch_source(pos, quats, scales, opac, p_eval, known):
    import torch

    from tools.gfm.eval import vote_gpu as G

    t = lambda x, dt=torch.float64: torch.as_tensor(np.asarray(x), dtype=dt)  # noqa: E731
    return G.Source(positions=t(pos), precision=G.precision6(t(quats), t(scales)), opacities=t(opac),
                    p_eval=t(p_eval), known=torch.as_tensor(np.asarray(known), dtype=torch.bool))


def test_torch_vote_equals_numpy_vote_including_fallbacks(monkeypatch):
    import torch

    from tools.gfm.eval import vote_gpu as G

    rng = np.random.default_rng(7)
    n, E = 400, 4
    pos = rng.uniform(-3, 3, (n, 3))
    q = Rotation.random(n, random_state=1).as_quat()
    quats = np.stack([q[:, 3], q[:, 0], q[:, 1], q[:, 2]], -1)
    scales = rng.uniform(0.05, 0.4, (n, 3))
    opac = rng.uniform(0.2, 1.0, n)
    p = rng.dirichlet(np.ones(E), n)
    p[rng.uniform(size=n) < 0.15] = 0.0  # known Gaussians whose mass was all dropped (ignore classes)
    known = rng.uniform(size=n) > 0.5
    pts = rng.uniform(-4.5, 4.5, (300, 3))

    def numpy_source():
        return V.Source(positions=pos, quats=quats, scales=scales, opacities=opac,
                        labels=lambda i: (p[i].astype(np.float32), known[i]))

    ref = V.vote(pts, [numpy_source()], E)
    assert {V.UNKNOWN, V.UNCOVERED} <= set(ref.tolist())  # all three branches occur
    src = _torch_source(pos, quats, scales, opac, p, known)
    got = G.vote(torch.as_tensor(pts), [src], E).numpy()
    np.testing.assert_array_equal(got, ref)
    # tiny budgets force many groups: the result must not move
    monkeypatch.setattr(G, "MAX_RAW_PAIRS", 200)
    monkeypatch.setattr(G, "CHUNK", 37)
    np.testing.assert_array_equal(G.vote(torch.as_tensor(pts), [_torch_source(pos, quats, scales, opac, p, known)],
                                         E).numpy(), ref)
    # plan v1 readout: every radius, no fallback
    for r in (0.1, 0.2, 0.3):
        ref_r = V.vote(pts, [numpy_source()], E, r_vote=r, r_fallback=None)
        got_r = G.vote(torch.as_tensor(pts), [_torch_source(pos, quats, scales, opac, p, known)], E, r_vote=r,
                       r_fallback=None).numpy()
        np.testing.assert_array_equal(got_r, ref_r)


def test_torch_vote_two_sources_and_hist_to_eval():
    import torch

    from tools.gfm.eval import vote_gpu as G

    static = _torch_source([[0.0, 0, 0]], [[1.0, 0, 0, 0]], [[0.3] * 3], [0.5], [[1.0, 0.0]], [True])
    dynamic = _torch_source([[0.0, 0, 0]], [[1.0, 0, 0, 0]], [[0.3] * 3], [0.9], [[0.0, 1.0]], [True])
    assert G.vote(torch.zeros(1, 3, dtype=torch.float64), [static, dynamic], 2).tolist() == [1]
    M = torch.zeros(3, 2)
    M[0, 0] = M[1, 1] = 1.0
    H = torch.zeros(3, 32)
    H[0, 0], H[0, 1], H[1, 2], H[2, 0] = 3.0, 1.0, 4.0, 0.5
    p, known = G.hist_to_eval(H, 3, M, 1.0)
    p_ref, known_ref = V.hist_to_eval(H.numpy(), 3, M.numpy(), 1.0)
    np.testing.assert_allclose(p.numpy(), p_ref, atol=1e-6)
    np.testing.assert_array_equal(known.numpy(), known_ref)
