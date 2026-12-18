"""Annotated 3D boxes of nuScenes, AV2 and Waymo as index ``tracks`` (``export_index.py --tracks``, off by default).

Same format as OpenScene's ``tracks``, read by ``instant_nurec/datasets/pmt_index.py``::

    tracks: {id: {"label": str, "dims": (3,) l/w/h along box x/y/z, "timestamps_us": (n,) int64,
                  "T_box_world": (n, 4, 4) float64}}   # box centre, x along the length, in the index's world

PMTIndexDataset uses them twice: ``cuboid_tracks`` (motion supervision, opt-in) and, with ``outside_supervision``,
``_mover_mask``, which invalidates moving boxes in the frames outside the context window.

| source | file | id | rate | frame |
|---|---|---|---|---|
| nuScenes | ``v1.0-trainval/sample_annotation.json`` | ``instance_token`` | 2 Hz keyframes | global; ``size`` is w/l/h |
| AV2 | ``<log>/annotations.feather`` (train / val only) | ``track_uuid`` | 10 Hz LiDAR sweeps | ego at the sweep |
| Waymo | ``waymo_ns/<segment>/annotation.json`` | ``gid`` | 10 Hz | world = the index rig's |

Waymo's ``annotation.json`` comes from ``tools/moge_labels/preprocess/waymo.py::extract_frame_annotation``: centre =
``frame.pose @ box centre``, rotation = wxyz quaternion of ``pose[:3, :3] @ Rz(heading)``, size = length / width /
height. nuScenes boxes sit in the z = 0 ego-pose frame like its LiDAR, so with the pitch-integrated ego z
(``--nusc-pitch-z``) each box is lifted by z at its keyframe (``z_of_t``).

Labels: each dataset's own class name, except people and ridden cycles, which take the names in
``NCoreInstantNuRecDataset.UNCONDITIONALLY_DYNAMIC_LABELS`` so the loader treats them as always moving
(``ALIASES_*``). Parked cycles keep their native name and move only by the travel rule. ``dims`` is the median over
a track's boxes (nuScenes and Waymo sizes vary slightly from frame to frame). One box per (track, timestamp).
"""

from __future__ import annotations

import numpy as np

from scipy.spatial.transform import Rotation


ALIASES_NUSC = {
    "human.pedestrian.adult": "pedestrian", "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian", "human.pedestrian.police_officer": "pedestrian",
    "human.pedestrian.personal_mobility": "pedestrian", "human.pedestrian.wheelchair": "pedestrian",
    "human.pedestrian.stroller": "stroller",
}
NUSC_RIDDEN = {"vehicle.bicycle": "bicycle", "vehicle.motorcycle": "motorcycle"}  # if any box is cycle.with_rider
ALIASES_AV2 = {
    "PEDESTRIAN": "pedestrian", "OFFICIAL_SIGNALER": "pedestrian", "WHEELCHAIR": "pedestrian", "STROLLER": "stroller",
    "BICYCLIST": "cyclist", "MOTORCYCLIST": "motorcycle_with_rider", "WHEELED_RIDER": "rider",
}
ALIASES_WAYMO: dict[str, str] = {}  # its "pedestrian" and "cyclist" already are the loader's names


def _pose(R: np.ndarray, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def _finish(raw: dict) -> dict:
    """{id: {label, dims: [(3,)], t: [int], T: [(4, 4)]}} -> the index format, time-sorted, one box per timestamp."""
    out = {}
    for tid, r in raw.items():
        t = np.asarray(r["t"], np.int64)
        order = np.argsort(t, kind="stable")
        keep = order[np.concatenate([[True], np.diff(t[order]) > 0])]
        out[str(tid)] = {"label": r["label"], "dims": np.median(np.asarray(r["dims"], np.float64), axis=0),
                         "timestamps_us": t[keep], "T_box_world": np.stack(r["T"])[keep].astype(np.float64)}
    return out


def tracks_nusc(nusc, scene_name: str, z_of_t=None) -> dict:
    """Every annotated instance of a nuScenes scene. ``z_of_t(t_s)`` lifts each box (the pitch-integrated ego z)."""
    scene = next(s for s in nusc.scene if s["name"] == scene_name)
    raw, ridden, token = {}, set(), scene["first_sample_token"]
    while token:
        sample = nusc.get("sample", token)
        dz = 0.0 if z_of_t is None else float(z_of_t(sample["timestamp"] / 1e6))
        for ann_token in sample["anns"]:
            a = nusc.get("sample_annotation", ann_token)
            cat = a["category_name"]
            if any(nusc.get("attribute", x)["name"] == "cycle.with_rider" for x in a["attribute_tokens"]):
                ridden.add(a["instance_token"])
            w, length, h = a["size"]
            centre = np.asarray(a["translation"], np.float64) + [0.0, 0.0, dz]
            w_, x, y, z = a["rotation"]
            r = raw.setdefault(a["instance_token"], {"label": ALIASES_NUSC.get(cat, cat), "dims": [], "t": [], "T": []})
            r["dims"].append((length, w, h))
            r["t"].append(int(sample["timestamp"]))
            r["T"].append(_pose(Rotation.from_quat([x, y, z, w_]).as_matrix(), centre))
        token = sample["next"]
    for tid in ridden:
        raw[tid]["label"] = NUSC_RIDDEN.get(raw[tid]["label"], raw[tid]["label"])
    return _finish(raw)


def tracks_av2(annotations, city_SE3_ego: dict) -> dict:
    """AV2 ``annotations.feather`` (a DataFrame; boxes in the ego frame at ``timestamp_ns``) -> city-frame tracks.
    ``city_SE3_ego``: {timestamp_ns: SE3} as ``av2.utils.io.read_city_SE3_ego`` returns it."""
    df = annotations
    R_ego = Rotation.from_quat(df[["qx", "qy", "qz", "qw"]].to_numpy(np.float64)).as_matrix()
    t_ego = df[["tx_m", "ty_m", "tz_m"]].to_numpy(np.float64)
    raw = {}
    for i, (ts, uuid, cat) in enumerate(zip(df["timestamp_ns"].to_numpy(), df["track_uuid"], df["category"])):
        T_city_ego = np.asarray(city_SE3_ego[int(ts)].transform_matrix, np.float64)
        r = raw.setdefault(uuid, {"label": ALIASES_AV2.get(cat, cat), "dims": [], "t": [], "T": []})
        r["dims"].append((df["length_m"].iat[i], df["width_m"].iat[i], df["height_m"].iat[i]))
        r["t"].append(int(ts) // 1000)
        r["T"].append(T_city_ego @ _pose(R_ego[i], t_ego[i]))
    return _finish(raw)


def tracks_waymo(frames: list[dict]) -> dict:
    """``annotation.json['frames']`` of a waymo_ns segment (world-frame boxes) -> tracks."""
    raw = {}
    for f in frames:
        t_us = round(f["timestamp"] * 1e6)
        for o in f["objects"]:
            w, x, y, z = o["rotation"]
            r = raw.setdefault(o["gid"], {"label": ALIASES_WAYMO.get(o["type"], o["type"]), "dims": [], "t": [],
                                          "T": []})
            r["dims"].append(o["size"])
            r["t"].append(t_us)
            r["T"].append(_pose(Rotation.from_quat([x, y, z, w]).as_matrix(), o["translation"]))
    return _finish(raw)
