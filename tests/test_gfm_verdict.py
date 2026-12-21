# SPDX-License-Identifier: Apache-2.0
"""G-05b E-sem metrics and the paired-bootstrap verdict (tools/gfm/eval): synthetic confusions, CPU only."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tools.gfm.eval import metrics, verdict


def _conf(tp: int, miss: int) -> np.ndarray:
    """Single-class scene: ``tp`` points of class 0 predicted right, ``miss`` left uncovered. IoU_0 = tp / (tp + miss)."""
    c = np.zeros((metrics.N_CLASSES, metrics.N_PRED_COLS), dtype=np.int64)
    c[0, 0] = tp
    c[0, metrics.COL_UNCOVERED] = miss
    return c


def _arm(name, scenes: dict, cache_hash="h", frames=None) -> verdict.Arm:
    frames = frames if frames is not None else [[s, "CAM_FRONT", 1000] for s in scenes]
    return verdict.Arm(name, cache_hash, frames, scenes)


def _run(a, b, **kw):
    return verdict.run_verdict(a, b, n_resamples=500, **kw)


# --- metrics ---------------------------------------------------------------------------------------------------


def test_pooled_miou_hand_computed_with_miss_rule():
    gt = np.array([0, 0, 0, 0, 1, 1, 1, 255], dtype=np.uint8)
    pred = np.array([0, 0, 1, 254, 1, 255, 0, 0], dtype=np.uint8)
    conf = metrics.confusion(pred, gt)
    assert conf.shape == (16, 18) and conf.sum() == 7  # the GT-ignore point is dropped
    assert conf[0, 0] == 2 and conf[0, 1] == 1 and conf[0, metrics.COL_UNKNOWN] == 1
    assert conf[1, 1] == 1 and conf[1, 0] == 1 and conf[1, metrics.COL_UNCOVERED] == 1
    # class 0: TP 2, FN 2 (one wrong class, one unknown), FP 1; class 1: TP 1, FN 2 (one wrong, one uncovered), FP 1
    iou = metrics.per_class_iou(conf)
    assert iou[0] == pytest.approx(40.0) and iou[1] == pytest.approx(25.0)
    assert np.isnan(iou[2:]).all()  # classes absent from GT are not averaged
    assert metrics.miou(conf) == pytest.approx(32.5)
    # covered-only drops the unknown / uncovered columns: class 0 2/(2+1+1), class 1 1/(1+1+1)
    assert metrics.miou(conf, covered_only=True) == pytest.approx((50.0 + 100.0 / 3) / 2)
    assert metrics.coverage(conf) == pytest.approx(100.0 * 5 / 7)


def test_unknown_and_uncovered_are_no_false_positives():
    gt = np.array([0, 1, 1], dtype=np.uint8)
    # same hits; the miss of the class-1 points is unknown / uncovered, never a false positive for class 0
    conf = metrics.confusion(np.array([0, 254, 255], dtype=np.uint8), gt)
    assert metrics.per_class_iou(conf)[0] == pytest.approx(100.0)
    assert metrics.per_class_iou(conf)[1] == pytest.approx(0.0)
    assert metrics.miou(conf) == pytest.approx(50.0)
    # covered-only: class 1 has no covered GT point, so it is not averaged
    assert metrics.miou(conf, covered_only=True) == pytest.approx(100.0)


def test_confusion_rejects_bad_labels_and_sums_additively():
    with pytest.raises(ValueError):
        metrics.confusion(np.array([16], dtype=np.uint8), np.array([0], dtype=np.uint8))
    with pytest.raises(ValueError):
        metrics.confusion(np.array([0], dtype=np.uint8), np.array([16], dtype=np.uint8))
    rng = np.random.default_rng(0)
    pred = rng.integers(0, 16, 200).astype(np.uint8)
    gt = rng.integers(0, 16, 200).astype(np.uint8)
    np.testing.assert_array_equal(
        metrics.confusion(pred, gt), metrics.confusion(pred[:70], gt[:70]) + metrics.confusion(pred[70:], gt[70:])
    )


def test_range_bins_partition_points():
    gt = np.zeros(6, dtype=np.uint8)
    pred = np.array([0, 0, 255, 0, 255, 0], dtype=np.uint8)
    ranges = np.array([5.0, 10.0, 19.9, 25.0, 40.0, 50.0])  # 10.0 belongs to 10-20; 50.0 to the last bin
    bins = metrics.range_bin_confusions(pred, gt, ranges)
    assert list(bins) == ["0-10", "10-20", "20-30", "30-50"]
    assert [int(c.sum()) for c in bins.values()] == [1, 2, 1, 2]
    assert bins["10-20"][0, 0] == 1 and bins["10-20"][0, metrics.COL_UNCOVERED] == 1
    assert sum(c.sum() for c in bins.values()) == 6


def test_batched_miou_matches_single():
    confs = np.stack([_conf(90, 10), _conf(50, 50)])
    np.testing.assert_allclose(metrics.miou(confs), [90.0, 50.0])


# --- verdict outcomes ------------------------------------------------------------------------------------------


def test_classify_boundaries():
    assert verdict.classify(-2.0, 5.0, 2.0) == "matches_or_beats"
    assert verdict.classify(-2.0001, 5.0, 2.0) == "inconclusive"
    assert verdict.classify(-9.0, -2.0001, 2.0) == "clearly_loses"
    assert verdict.classify(-9.0, -2.0, 2.0) == "inconclusive"


def _uniform_arms(tp_a, tp_b, n=12):
    scenes = [f"scene-{i:04d}" for i in range(n)]
    return (
        _arm("b3", {s: _conf(tp_a, 100 - tp_a) for s in scenes}),
        _arm("b1", {s: _conf(tp_b, 100 - tp_b) for s in scenes}),
    )


def test_outcome_matches_or_beats():
    a, b = _uniform_arms(90, 80)  # identical scenes: D = +10 in every resample
    res = _run(a, b)
    bd = res["binding"]
    assert bd["d_point"] == pytest.approx(10.0)
    assert bd["ci95"] == pytest.approx([10.0, 10.0])
    assert bd["outcome"] == "matches_or_beats"


def test_outcome_within_margin_is_matches():
    a, b = _uniform_arms(89, 90)  # D = -1 point, inside delta = 2
    assert _run(a, b, delta=2.0)["binding"]["outcome"] == "matches_or_beats"
    assert _run(a, b, delta=0.5)["binding"]["outcome"] == "clearly_loses"


def test_outcome_clearly_loses():
    a, b = _uniform_arms(70, 90)  # D = -20
    bd = _run(a, b)["binding"]
    assert bd["d_point"] == pytest.approx(-20.0)
    assert bd["outcome"] == "clearly_loses"


def test_outcome_inconclusive():
    # half the scenes A is perfect and B useless, the other half the reverse: D swings widely around 0
    scenes = [f"scene-{i:04d}" for i in range(10)]
    ca = {s: _conf(100, 0) if i < 5 else _conf(0, 100) for i, s in enumerate(scenes)}
    cb = {s: _conf(0, 100) if i < 5 else _conf(100, 0) for i, s in enumerate(scenes)}
    res = _run(_arm("b3", ca), _arm("b1", cb))
    lo, hi = res["binding"]["ci95"]
    assert lo < -2.0 < hi and hi > 2.0
    assert res["binding"]["outcome"] == "inconclusive"


def test_paired_draw_and_reproducibility():
    a, b = _uniform_arms(90, 80)
    r1, r2 = _run(a, b, seed=3), _run(a, b, seed=3)
    assert r1 == r2
    # pairing: the identical scenes give a constant D only because both arms use the same resampled scenes
    assert r1["binding"]["n_resamples_valid"] == 500


def test_strata_and_json_fields():
    scenes = ["scene-0925", "scene-0183", "scene-0001", "scene-0002", "scene-0003"]
    a = _arm("b3", {s: _conf(60 if s in verdict.FAILING_STRATUM else 90, 0) for s in scenes})
    b = _arm("b1", {s: _conf(90, 0) if s in verdict.FAILING_STRATUM else _conf(80, 0) for s in scenes})
    for arm in (a, b):  # make every scene's mIoU a plain tp / (tp + 100 - tp) ratio
        arm.scenes = {k: _conf(int(v[0, 0]), 100 - int(v[0, 0])) for k, v in arm.scenes.items()}
    res = _run(a, b)
    assert res["strata"]["failing"]["scenes"] == ["scene-0183", "scene-0925"]
    assert res["strata"]["remaining"]["scenes"] == ["scene-0001", "scene-0002", "scene-0003"]
    assert res["strata"]["failing"]["d_point"] == pytest.approx(60.0 - 90.0)
    assert res["strata"]["remaining"]["d_point"] == pytest.approx(10.0)
    assert res["strata"]["failing"]["outcome"] == "clearly_loses"
    assert res["stratum_missing_from_arms"] == ["scene-0315", "scene-0927"]
    for key in ("delta", "n_resamples", "seed", "scenes", "binding", "strata", "unit"):
        assert key in res
    assert res["delta"] == 1.0 and res["seed"] == 0  # default margin: plan v1 §10, 1.0 mIoU


def test_empty_stratum_is_reported_not_crashed():
    a, b = _uniform_arms(90, 80, n=3)
    assert _run(a, b)["strata"]["failing"]["scenes"] == []


# --- refusals --------------------------------------------------------------------------------------------------


def test_refuses_mismatched_frames():
    scenes = {"scene-0001": _conf(90, 10)}
    a = _arm("b3", scenes, frames=[["scene-0001", "CAM_FRONT", 1000]])
    b = _arm("b1", scenes, frames=[["scene-0001", "CAM_FRONT", 1001]])
    with pytest.raises(verdict.VerdictError, match="differ"):
        _run(a, b)


def test_refuses_mismatched_cache_hash():
    scenes = {"scene-0001": _conf(90, 10)}
    with pytest.raises(verdict.VerdictError, match="cache_hash"):
        _run(_arm("b3", scenes, cache_hash="aaa"), _arm("b1", scenes, cache_hash="bbb"))


def test_refuses_mismatched_scene_sets():
    a = _arm("b3", {"scene-0001": _conf(90, 10)}, frames=[])
    b = _arm("b1", {"scene-0002": _conf(90, 10)}, frames=[])
    with pytest.raises(verdict.VerdictError, match="scene sets"):
        _run(a, b)


# --- file formats and CLI --------------------------------------------------------------------------------------


def test_cli_single_file_and_directory(tmp_path):
    scenes = [f"scene-{i:04d}" for i in range(4)]
    frames = [[s, "CAM_FRONT", 1000 + i] for i, s in enumerate(scenes)]
    ca = {s: _conf(90, 10) for s in scenes}
    cb = {s: _conf(80, 20) for s in scenes}
    verdict.write_arm_file(tmp_path / "b3.json", "b3", "h", frames, ca)
    bdir = tmp_path / "b1"
    bdir.mkdir()
    for s, f in zip(scenes, frames):
        (bdir / f"{s}.json").write_text(
            json.dumps({"scene": s, "cache_hash": "h", "frames": [f], "confusion": cb[s].tolist()})
        )
    out = tmp_path / "out" / "verdict.json"
    rc = verdict.main(["--a", str(tmp_path / "b3.json"), "--b", str(bdir), "--delta", "2", "--n-resamples", "200",
                       "--out", str(out)])
    assert rc == 0
    res = json.loads(out.read_text())
    assert res["binding"]["outcome"] == "matches_or_beats" and res["binding"]["d_point"] == pytest.approx(10.0)
    assert res["scenes"] == scenes


def test_cli_refuses_with_nonzero_exit(tmp_path):
    scenes = {"scene-0001": _conf(90, 10)}
    verdict.write_arm_file(tmp_path / "a.json", "b3", "aaa", [["scene-0001", "CAM_FRONT", 1]], scenes)
    verdict.write_arm_file(tmp_path / "b.json", "b1", "bbb", [["scene-0001", "CAM_FRONT", 1]], scenes)
    out = tmp_path / "v.json"
    assert verdict.main(["--a", str(tmp_path / "a.json"), "--b", str(tmp_path / "b.json"), "--out", str(out)]) == 2
    assert not out.exists()
