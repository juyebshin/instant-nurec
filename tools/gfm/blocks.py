"""Exact keyframe windows for the B0 export (G-05b plan Step 0c, C-subclass).

B0 is the geo fine-tune read out as F0 (PMT ``scripts/inurec_road_run.py``) reads it: keyframes only (the model
trained on nuScenes keyframe context), consecutive non-overlapping windows of 8 keyframes, the last window shifted
back to end at the last keyframe, each keyframe read out by exactly one window. The CLI's sampler cannot give these
windows (it fails on 99/99 geo-val scenes, plan section 2), so ``KeyframeBlocksPMTIndexDataset`` overrides the
two sampling hooks of ``PMTIndexDataset``. Nothing under ``instant_nurec/`` changes; ``export_b0.py`` swaps the
class in for one predict run. Moving this into ``instant_nurec/`` behind a default-off config field is a later task.
"""

from __future__ import annotations

import numpy as np

from instant_nurec.datasets.pmt_index import PMTIndexDataset


def windows(n: int, t: int) -> list[tuple[int, list[int]]]:
    """[(start, frames read out from this window)], each frame exactly once (PMT ``inurec_road_run.windows``)."""
    if n <= t:
        return [(0, list(range(n)))]
    out = [(s, list(range(s, s + t))) for s in range(0, n - t + 1, t)]
    done = out[-1][0] + t
    if done < n:
        out.append((n - t, list(range(done, n))))
    return out


def is_keyframe(frame: dict) -> bool:
    """nuScenes keyframes are the images under ``samples/`` (sweeps live under ``sweeps/``)."""
    return "/samples/" in str(frame["img"])


def keyframe_indices(index: dict, camera: str) -> list[int]:
    """Positions of ``camera``'s keyframes in ``index['frames'][camera]``, cross-checked against the depth labels
    (MoGe-3 depth exists on keyframes only): if the camera has any depth, the two sets must agree."""
    frames = index["frames"][camera]
    kf = [i for i, f in enumerate(frames) if is_keyframe(f)]
    with_depth = [i for i, f in enumerate(frames) if f.get("depth") is not None]
    if with_depth and with_depth != kf:
        raise ValueError(f"{index.get('_path', index.get('sequence_id'))} {camera}: keyframes by path "
                         f"({len(kf)}) and by depth ({len(with_depth)}) disagree")
    if not kf:
        raise ValueError(f"{index.get('_path', index.get('sequence_id'))} {camera}: no keyframe")
    return kf


N_INSTANCES = 0  # bumped by every KeyframeBlocksPMTIndexDataset; export_b0.py checks the swap took effect


class KeyframeBlocksPMTIndexDataset(PMTIndexDataset):
    """``PMTIndexDataset`` whose predict chunks are F0's keyframe windows.

    - context candidates: keyframes only (``is_keyframe``), on every camera;
    - chunk ``k``: window ``k`` of ``windows(K, n_frames_per_sample)`` on the reference camera (``camera_ids[0]``),
      i.e. ``n_frames_per_sample`` consecutive keyframes, the last window shifted back; other cameras take their
      keyframe nearest in time to each reference frame (as ``_sample_context`` matches cameras); ``{}`` past the
      last window, which the predict loop drops.
    """

    def __init__(self, *args, **kwargs):
        global N_INSTANCES
        super().__init__(*args, **kwargs)
        if self.config.frame_batch_sampler is None:
            raise ValueError("KeyframeBlocksPMTIndexDataset is for predict (frame_batch_sampler set)")
        N_INSTANCES += 1

    def _context_candidates(self, index, camera: str) -> list[int]:
        return keyframe_indices(index, camera)

    def block_windows(self, index) -> list[tuple[int, list[int]]]:
        """``windows(K, n)`` over the reference camera's keyframes (positions within the keyframe list)."""
        n = self.config.n_frames_per_sample
        k = len(self._context_candidates(index, self.config.camera_ids[0]))
        if k < n:
            raise ValueError(f"{index['_path']}: {k} keyframes, fewer than a window of {n}")
        return windows(k, n)

    def _sequential_context(self, index, sample_idx: int) -> dict[str, list[int]]:
        blocks = self.block_windows(index)
        if sample_idx >= len(blocks):
            return {}
        n = self.config.n_frames_per_sample
        cams = self.config.camera_ids
        start = blocks[sample_idx][0]
        ref = self._context_candidates(index, cams[0])[start:start + n]
        ref_t = np.array([index["frames"][cams[0]][i]["t_us"] for i in ref], np.int64)
        out = {cams[0]: ref}
        for cam in cams[1:]:
            cand = self._context_candidates(index, cam)
            t = np.array([index["frames"][cam][i]["t_us"] for i in cand], np.int64)
            out[cam] = [cand[int(np.abs(t - rt).argmin())] for rt in ref_t]
        return out
