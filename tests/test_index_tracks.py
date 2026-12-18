"""tools/index_export/tracks.py on synthetic annotations of nuScenes, AV2 and Waymo."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from scipy.spatial.transform import Rotation

from instant_nurec.datasets.instantnurec_ncore import NCoreInstantNuRecDataset
from tools.index_export import tracks as T


YAW90_WXYZ = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]  # 90 deg about z


def _check_format(tracks):
    for tr in tracks.values():
        assert tr["timestamps_us"].dtype == np.int64 and np.all(np.diff(tr["timestamps_us"]) > 0)
        assert tr["T_box_world"].dtype == np.float64 and tr["T_box_world"].shape == (len(tr["timestamps_us"]), 4, 4)
        assert tr["dims"].shape == (3,)


class FakeNusc:
    def __init__(self):
        self.scene = [{"name": "scene-x", "first_sample_token": "s0"}]
        self.t = {"attribute": {"a_ride": {"name": "cycle.with_rider"}, "a_park": {"name": "cycle.without_rider"}},
                  "sample": {}, "sample_annotation": {}}
        boxes = {  # instance -> (category, [attribute token per sample])
            "bike": ("vehicle.bicycle", ["a_park", "a_ride"]),
            "parked": ("vehicle.motorcycle", ["a_park", "a_park"]),
            "ped": ("human.pedestrian.adult", [None, None]),
            "car": ("vehicle.car", [None, None]),
        }
        for k, ts in enumerate([1_000_000, 1_500_000]):
            anns = []
            for inst, (cat, attrs) in boxes.items():
                tok = f"{inst}{k}"
                self.t["sample_annotation"][tok] = {
                    "instance_token": inst, "category_name": cat, "attribute_tokens": [attrs[k]] if attrs[k] else [],
                    "size": [0.6, 1.8 + 0.1 * k, 1.2], "translation": [10.0 + k, 5.0, 0.5], "rotation": YAW90_WXYZ}
                anns.append(tok)
            self.t["sample"][f"s{k}"] = {"timestamp": ts, "anns": anns, "next": "s1" if k == 0 else ""}

    def get(self, table, token):
        return self.t[table][token]


def test_nusc_dims_rotation_labels_and_z_lift():
    tracks = T.tracks_nusc(FakeNusc(), "scene-x", z_of_t=lambda t_s: 2.0 * t_s)
    _check_format(tracks)
    assert {k: v["label"] for k, v in tracks.items()} == {
        "bike": "bicycle", "parked": "vehicle.motorcycle", "ped": "pedestrian", "car": "vehicle.car"}
    car = tracks["car"]
    np.testing.assert_allclose(car["dims"], [1.85, 0.6, 1.2])  # size is w / l / h; dims l / w / h, median
    np.testing.assert_allclose(car["T_box_world"][:, :3, 0], [[0, 1, 0]] * 2, atol=1e-12)  # x along the length
    np.testing.assert_allclose(car["T_box_world"][:, :3, 3], [[10, 5, 0.5 + 2.0], [11, 5, 0.5 + 3.0]])
    np.testing.assert_array_equal(car["timestamps_us"], [1_000_000, 1_500_000])
    no_lift = T.tracks_nusc(FakeNusc(), "scene-x")
    np.testing.assert_allclose(no_lift["car"]["T_box_world"][:, 2, 3], [0.5, 0.5])


def test_av2_ego_to_city_sorted_and_aliased():
    T_city_ego = {ts: np.eye(4) for ts in (2_000_000_000, 2_100_000_000)}
    T_city_ego[2_100_000_000][:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    T_city_ego[2_100_000_000][:3, 3] = [100.0, 0.0, 3.0]
    poses = {ts: SimpleNamespace(transform_matrix=m) for ts, m in T_city_ego.items()}
    df = pd.DataFrame({  # rows out of time order on purpose
        "timestamp_ns": [2_100_000_000, 2_000_000_000, 2_000_000_000], "track_uuid": ["u1", "u1", "u2"],
        "category": ["BICYCLIST", "BICYCLIST", "REGULAR_VEHICLE"], "length_m": [1.7, 1.7, 4.5],
        "width_m": [0.6, 0.6, 1.9], "height_m": [1.8, 1.8, 1.5], "qw": [1.0, 1.0, 1.0], "qx": [0.0] * 3,
        "qy": [0.0] * 3, "qz": [0.0] * 3, "tx_m": [5.0, 5.0, 10.0], "ty_m": [0.0] * 3, "tz_m": [0.7, 0.7, 0.8]})
    tracks = T.tracks_av2(df, poses)
    _check_format(tracks)
    u1 = tracks["u1"]
    assert u1["label"] == "cyclist" and tracks["u2"]["label"] == "REGULAR_VEHICLE"
    np.testing.assert_array_equal(u1["timestamps_us"], [2_000_000, 2_100_000])
    np.testing.assert_allclose(u1["T_box_world"][0, :3, 3], [5.0, 0.0, 0.7])
    np.testing.assert_allclose(u1["T_box_world"][1, :3, 3], [100.0, 5.0, 3.7], atol=1e-12)  # rotated ego, then offset
    np.testing.assert_allclose(u1["T_box_world"][1, :3, 0], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(u1["dims"], [1.7, 0.6, 1.8])


def test_waymo_quaternion_rounding_and_duplicates():
    frames = [
        {"timestamp": 1550083467.34637, "objects": [
            {"gid": "g", "type": "cyclist", "translation": [1.0, 2.0, 3.0], "size": [1.8, 0.7, 1.6],
             "rotation": YAW90_WXYZ, "is_moving": True}]},
        {"timestamp": 1550083467.34637, "objects": [  # same frame twice: one box kept
            {"gid": "g", "type": "cyclist", "translation": [9.0, 9.0, 9.0], "size": [1.8, 0.7, 1.6],
             "rotation": YAW90_WXYZ, "is_moving": True}]},
        {"timestamp": 1550083467.44637, "objects": [
            {"gid": "g", "type": "cyclist", "translation": [1.5, 2.0, 3.0], "size": [1.8, 0.7, 1.6],
             "rotation": YAW90_WXYZ, "is_moving": True}]},
    ]
    tracks = T.tracks_waymo(frames)
    _check_format(tracks)
    g = tracks["g"]
    np.testing.assert_array_equal(g["timestamps_us"], [1550083467346370, 1550083467446370])
    np.testing.assert_allclose(g["T_box_world"][:, :3, 3], [[1, 2, 3], [1.5, 2, 3]])
    np.testing.assert_allclose(g["T_box_world"][0, :3, 0], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(g["dims"], [1.8, 0.7, 1.6])


def test_aliases_are_always_dynamic_in_the_loader():
    targets = set(T.ALIASES_NUSC.values()) | set(T.NUSC_RIDDEN.values()) | set(T.ALIASES_AV2.values()) | {
        "pedestrian", "cyclist"}  # Waymo's own names
    assert targets <= NCoreInstantNuRecDataset.UNCONDITIONALLY_DYNAMIC_LABELS
    parked = {"vehicle.bicycle", "vehicle.motorcycle", "BICYCLE", "MOTORCYCLE", "WHEELED_DEVICE"}  # native names kept
    assert not parked & NCoreInstantNuRecDataset.UNCONDITIONALLY_DYNAMIC_LABELS
