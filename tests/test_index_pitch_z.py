"""tools/index_export/pitch_z.py on a synthetic nuScenes scene: a drive up a constant grade, with yaw and roll."""

import numpy as np
import pytest

from pyquaternion import Quaternion

from tools.index_export.pitch_z import patch_ego_poses, scene_pitch_z


GRADE = np.deg2rad(4.0)
STEP = 0.5  # planar metres per LiDAR frame


class FakeNusc:
    """The tables pitch_z reads: scene, sample, sample_data (chains), ego_pose. One LiDAR chain at 20 Hz along a
    curve (yaw changes) pitched up by GRADE with a varying roll; one camera chain at 12 Hz, offset in time."""

    def __init__(self, n_lidar=40):
        self.tables = {"sample_data": {}, "ego_pose": {}, "sample": {}}
        self.scene = [{"name": "scene-x", "first_sample_token": "s0"}]
        lidar_t = [1_000_000 + 50_000 * i for i in range(n_lidar)]
        heading = np.cumsum(np.full(n_lidar, 0.02))
        xy = np.cumsum(STEP * np.stack([np.cos(heading), np.sin(heading)], 1), 0)
        self.true_z = np.concatenate([[0.0], np.cumsum(np.full(n_lidar - 1, STEP * np.sin(GRADE)))])
        rot = [Quaternion(axis=[0, 0, 1], angle=h) * Quaternion(axis=[0, 1, 0], angle=-GRADE)
               * Quaternion(axis=[1, 0, 0], angle=0.05 * np.sin(i)) for i, h in enumerate(heading)]
        self._chain("LIDAR_TOP", lidar_t, lambda i: (xy[i], rot[i]))
        cam_t = [lidar_t[0] + 10_000 + 83_333 * i for i in range((lidar_t[-1] - lidar_t[0]) // 83_333)]
        self.cam_t = np.asarray(cam_t)
        self._chain("CAM_FRONT", cam_t, lambda i: (xy[0], rot[0]))  # camera poses' own x, y are not read
        self.tables["sample"]["s0"] = {"data": {"LIDAR_TOP": "LIDAR_TOP0", "CAM_FRONT": "CAM_FRONT0"}}

    def _chain(self, ch, times, pose):
        for i, t in enumerate(times):
            p, q = pose(i)
            self.tables["ego_pose"][f"ep_{ch}{i}"] = {"translation": [float(p[0]), float(p[1]), 0.0],
                                                     "rotation": list(q.elements)}
            self.tables["sample_data"][f"{ch}{i}"] = {
                "timestamp": t, "ego_pose_token": f"ep_{ch}{i}", "next": f"{ch}{i + 1}" if i + 1 < len(times) else ""}

    def get(self, table, token):
        return self.tables[table][token]


def test_constant_grade_recovered_with_yaw_and_roll():
    nusc = FakeNusc()
    _, z = scene_pitch_z(nusc, "scene-x")
    assert z[0] == 0.0
    # dz = ds * R[2, 0] = ds * sin(grade); roll about the body x axis must not leak in
    np.testing.assert_allclose(z, nusc.true_z, atol=1e-9)


def test_patch_interpolates_cameras_and_is_idempotent():
    nusc = FakeNusc()
    t, z = scene_pitch_z(nusc, "scene-x")
    table = patch_ego_poses(nusc)
    cam = [nusc.get("ego_pose", f"ep_CAM_FRONT{i}")["translation"][2] for i in range(len(nusc.cam_t))]
    np.testing.assert_allclose(cam, np.interp(nusc.cam_t / 1e6, t, z), atol=1e-12)
    lidar = [nusc.get("ego_pose", f"ep_LIDAR_TOP{i}")["translation"][2] for i in range(len(z))]
    np.testing.assert_allclose(lidar, z, atol=1e-12)
    assert len(table) == len(z) + len(nusc.cam_t)
    assert patch_ego_poses(nusc) == pytest.approx(table)
