"""tools/gfm/blocks.py: F0's keyframe windows through a PMTIndexDataset subclass (G-05b plan Step 0c)."""

import pickle

import numpy as np
import pytest

from instant_nurec.config_schema.dataset import AdaptiveSequentialFrameBatchSamplerConfig, PMTIndexDatasetConfig
from instant_nurec.datasets.pmt_index import PMTIndexDataset
from instant_nurec.datasets.samplers import AdaptiveSequentialFrameBatchSampler
from tools.gfm import blocks
from tools.gfm.export_b0 import keyframe_blocks


CAMS = ["CAM_FRONT", "CAM_BACK"]


def _f0_windows(n, t):
    """PMT scripts/inurec_road_run.py windows(), copied verbatim as the reference."""
    if n <= t:
        return [(0, list(range(n)))]
    out = [(s, list(range(s, s + t))) for s in range(0, n - t + 1, t)]
    done = out[-1][0] + t
    if done < n:
        out.append((n - t, list(range(done, n))))
    return out


def _index(tmp_path, n_keyframes: int, sweeps_per_gap: int = 5):
    """nuScenes-like index: keyframes every 0.5 s under samples/ (with depth), sweeps between them under sweeps/.
    CAM_BACK fires 30 ms after CAM_FRONT."""
    frames = {}
    for c, cam in enumerate(CAMS):
        out = []
        for k in range(n_keyframes):
            t0 = 1_000_000 + k * 500_000 + c * 30_000
            out.append({"t_us": t0, "img": f"/d/samples/{cam}/{k}.jpg", "seg": None, "depth": f"/d/depth/{cam}/{k}.png"})
            if k + 1 < n_keyframes:
                for s in range(1, sweeps_per_gap + 1):
                    out.append({"t_us": t0 + s * 500_000 // (sweeps_per_gap + 1), "img": f"/d/sweeps/{cam}/{k}_{s}.jpg",
                                "seg": None, "depth": None})
        frames[cam] = out
    t = np.arange(800_000, 1_000_000 + n_keyframes * 500_000 + 200_000, 50_000, dtype=np.int64)
    poses = np.tile(np.eye(4), (len(t), 1, 1))
    poses[:, 0, 3] = np.arange(len(t)) * 0.25
    index = {
        "sequence_id": f"synthetic-{n_keyframes}",
        "cameras": {cam: {"K": np.eye(3), "wh": (1600, 900), "T_cam_ego": np.eye(4)} for cam in CAMS},
        "frames": frames,
        "rig": {"timestamps_us": t, "T_ego_world": poses},
        "semantic_lut": np.zeros(256, np.uint8),
    }
    path = tmp_path / f"synthetic-{n_keyframes}.pkl"
    with open(path, "wb") as f:
        pickle.dump(index, f)
    return path


def _config(path, n_samples=12):
    return PMTIndexDatasetConfig(
        index_paths=[str(path)], camera_ids=CAMS, n_frames_per_sample=8, context_requires_depth=False, depth=False,
        semantic_segmentation=False,
        frame_batch_sampler=AdaptiveSequentialFrameBatchSamplerConfig(
            n_frames_per_sample=8, n_samples_per_sequence=n_samples, max_frame_gap_timestamp_us=750_000),
    )


@pytest.mark.parametrize("n", [1, 7, 8, 9, 16, 39, 40, 41, 100])
def test_windows_match_f0(n):
    assert blocks.windows(n, 8) == _f0_windows(n, 8)


@pytest.mark.parametrize("k", [39, 40, 41])
def test_blocks_are_f0_windows_on_keyframes(tmp_path, k):
    ds = blocks.KeyframeBlocksPMTIndexDataset(_config(_index(tmp_path, k)), global_seed=0)
    index = ds.indexes[0]
    kf = {cam: [i for i, f in enumerate(index["frames"][cam]) if "/samples/" in f["img"]] for cam in CAMS}
    wins = _f0_windows(k, 8)
    readout = []
    for w, (start, ro) in enumerate(wins):
        chunk = ds._sequential_context(index, w)
        assert set(chunk) == set(CAMS)
        for cam in CAMS:
            assert chunk[cam] == kf[cam][start:start + 8]  # 8 consecutive keyframes, never a sweep
            assert len(set(chunk[cam])) == 8
            assert all("/samples/" in index["frames"][cam][i]["img"] for i in chunk[cam])
        readout += ro
    assert sorted(readout) == list(range(k))  # every keyframe read out exactly once
    for w in range(len(wins), 12):
        assert ds._sequential_context(index, w) == {}


def test_other_cameras_nearest_keyframe(tmp_path):
    ds = blocks.KeyframeBlocksPMTIndexDataset(_config(_index(tmp_path, 20)), global_seed=0)
    index = ds.indexes[0]
    chunk = ds._sequential_context(index, 1)
    t_front = [index["frames"]["CAM_FRONT"][i]["t_us"] for i in chunk["CAM_FRONT"]]
    t_back = [index["frames"]["CAM_BACK"][i]["t_us"] for i in chunk["CAM_BACK"]]
    assert np.all(np.array(t_back) - np.array(t_front) == 30_000)


def test_keyframe_depth_disagreement_raises(tmp_path):
    path = _index(tmp_path, 12)
    with open(path, "rb") as f:
        index = pickle.load(f)
    index["frames"]["CAM_FRONT"][1]["depth"] = "/d/depth/extra.png"  # a sweep with depth
    with pytest.raises(ValueError, match="disagree"):
        blocks.keyframe_indices(index, "CAM_FRONT")


def test_too_few_keyframes_raises(tmp_path):
    ds = blocks.KeyframeBlocksPMTIndexDataset(_config(_index(tmp_path, 5)), global_seed=0)
    with pytest.raises(ValueError, match="fewer than a window"):
        ds._sequential_context(ds.indexes[0], 0)


def test_parent_sampler_unchanged(tmp_path):
    """The parent class still chunks every frame (sweeps included) with the CLI's sampler."""
    path = _index(tmp_path, 40)
    parent = PMTIndexDataset(_config(path), global_seed=0)
    index = parent.indexes[0]
    cands = {cam: list(range(len(index["frames"][cam]))) for cam in CAMS}
    times = {cam: np.array([f["t_us"] for f in index["frames"][cam]], np.int64) for cam in CAMS}
    sampler = AdaptiveSequentialFrameBatchSampler(parent.config.frame_batch_sampler, 8)
    interval = parent._sequence_interval(index, times)
    n_sweeps = 0
    for k in range(12):
        picked = sampler.sample_frame_batch(k, times, [interval])
        expected = {cam: [cands[cam][j] for j in idxs] for cam, idxs in picked.items()}
        got = parent._sequential_context(index, k)
        assert got == expected
        n_sweeps += sum("/sweeps/" in index["frames"]["CAM_FRONT"][i]["img"] for i in got.get("CAM_FRONT", []))
    assert n_sweeps > 0  # the default sampler does pick sweeps: the reason for the subclass


def test_swap_is_scoped():
    import instant_nurec.datasets.pmt_index as pmt

    original = pmt.PMTIndexDataset
    with keyframe_blocks():
        assert pmt.PMTIndexDataset is blocks.KeyframeBlocksPMTIndexDataset
    assert pmt.PMTIndexDataset is original
