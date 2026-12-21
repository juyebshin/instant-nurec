"""One OpenScene / nuPlan PMT index log -> an NCore V4 sequence that NVIDIA NuRec can train on.

Standalone (not part of ``instant_nurec``); runs in the ``sjy-ncore`` conda env (python 3.12, ``nvidia-ncore==19.8.5``,
CPU torch), never in ``sjy-inurec``. Built from NuRec's template ``skills/nurec-onboard/ncore_template/ncore_example``.

    conda activate sjy-ncore
    python tools/index_export/index_to_ncore.py \
        --index data/index/geo/openscene_sweeps/train/<log>.pkl --out-dir /path/to/ncore

Input is the 10 Hz ``openscene_sweeps`` index (8 cameras at every nuPlan image, ~100 Hz ego poses, annotated boxes). The
sequence is written to ``<out-dir>/<sequence_id>/`` as an NCore ``directory`` store plus ``<sequence_id>.json``.

Conventions (checked on ``2021.09.14.18.43.41_veh-45_00885_00952_0-133``):

* World frame: the index world is UTM; the NCore world is UTM minus ``world_origin`` (the translation of the first pose
  of the 2 Hz index; rotation unchanged). It is the frame of the instant-nurec exports (PLY, ``cameras.npz``), so the
  PLY seeds NuRec with no transform. ``world_origin`` is also stored as the static ``world -> world_global`` pose
  (float64), so UTM = NCore world + ``world_origin``.
* ``rig`` = the index ego (nuPlan rear axle; OpenScene ``lidar2ego`` is the identity). ``T_rig_world`` = the index
  ``rig.T_ego_world`` (ego -> UTM, despite the name) with the origin subtracted. ``T_camera_rig`` = the index
  ``cameras[c].T_cam_ego`` (camera -> ego, OpenCV camera frame, which is NCore's).
* Cameras: raw (distorted) JPEG bytes unchanged, ``OpenCVPinholeCameraModelParameters`` from ``distortion`` {K, D, wh}
  (D = k1, k2, p1, p2, k3). The index ``K`` / ``wh`` (undistorted grid) are not used. Shutter GLOBAL: the source has no
  readout time, so nothing rolling can be modelled, and the index / loader are global-shutter too.
* Cuboids: index ``T_box_world`` is the box's geometric centre (measured against the merged LiDAR: the points' top is
  0.06 m below ``z + h/2``, 0.87 m below ``z + h``), ``dims`` = (length, width, height) along the box x / y / z; NCore
  ``BBox3`` has the same extents and a ``scipy`` ``"xyz"`` Euler rotation. Reference frame ``world``.
* LiDAR: not written. NCore has one LiDAR model, a structured spinning one (per-beam elevations, per-column azimuths,
  per-ray capture times). OpenScene only has ``MergedPointCloud`` (5 nuPlan LiDARs merged at 2 Hz into the ego frame, no
  per-ray time, no per-sensor pose), so a model would have to be invented. NuRec supports LiDAR-free shards; NuRec
  Onboard's validator still fails its "at least one LiDAR" check on them.
"""
import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
from ncore.data import (
    BBox3,
    CuboidTrackObservation,
    LabelSource,
    OpenCVPinholeCameraModelParameters,
    ShutterType,
)
from ncore.data.v4 import (
    CameraSensorComponent,
    CuboidsComponent,
    IntrinsicsComponent,
    MasksComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)
from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data.v4.types import ComponentGroupAssignments
from scipy.spatial.transform import Rotation

log = logging.getLogger("index_to_ncore")


def sequence_id_of(name: str) -> str:
    """NuRec finds aux stores by cutting the shard name at its first '.', so dots become '-'."""
    assert not any(ch == "/" or ch.isspace() for ch in name), name
    return name.replace(".", "-")


def world_origin_of(index_2hz: dict, index: dict) -> np.ndarray:
    """Translation of the first pose of the 2 Hz index (= the frame the instant-nurec exports are in)."""
    origin = np.asarray(index_2hz["rig"]["T_ego_world"][0], np.float64)[:3, 3].copy()
    first = np.asarray(index["rig"]["T_ego_world"][0], np.float64)[:3, 3]
    assert index_2hz["rig"]["timestamps_us"][0] == index["rig"]["timestamps_us"][0], "first pose is not a keyframe"
    assert np.abs(first - origin).max() < 1e-6, (first, origin)
    return origin


def pinhole_params(distortion: dict, shutter: ShutterType) -> OpenCVPinholeCameraModelParameters:
    """OpenCV (K, D = k1 k2 p1 p2 k3) on the raw image -> NCore pinhole (same formulas, K used as is)."""
    K, D = np.asarray(distortion["K"], np.float64), np.asarray(distortion["D"], np.float64).ravel()
    assert D.size == 5, D
    assert K[0, 1] == 0 and K[1, 0] == 0 and np.allclose(K[2], [0, 0, 1]), K
    k1, k2, p1, p2, k3 = D
    return OpenCVPinholeCameraModelParameters(
        resolution=np.array(distortion["wh"], dtype=np.uint64),
        shutter_type=shutter,
        principal_point=np.array([K[0, 2], K[1, 2]], np.float32),
        focal_length=np.array([K[0, 0], K[1, 1]], np.float32),
        radial_coeffs=np.array([k1, k2, k3, 0, 0, 0], np.float32),
        tangential_coeffs=np.array([p1, p2], np.float32),
        thin_prism_coeffs=np.zeros(4, np.float32),
    )


def box_observations(tracks: dict, t_start_us: int, t_end_us: int, world_origin: np.ndarray):
    """Index tracks -> CuboidTrackObservation list in the (re-referenced) world frame, geometric centres."""
    obs, n_dropped = [], 0
    for tok, tr in tracks.items():
        ts = np.asarray(tr["timestamps_us"], np.int64)
        assert (np.diff(ts) > 0).all(), tok
        length, width, height = (float(x) for x in tr["dims"])
        for t, T in zip(ts, np.asarray(tr["T_box_world"], np.float64)):
            if not t_start_us <= t <= t_end_us:  # a box outside the stored sensor coverage
                n_dropped += 1
                continue
            centre = T[:3, 3] - world_origin  # the index box pose is the geometric centre
            rot = Rotation.from_matrix(T[:3, :3]).as_euler("xyz")
            obs.append(CuboidTrackObservation(
                track_id=str(tok), class_id=str(tr["label"]), timestamp_us=int(t),
                reference_frame_id="world", reference_frame_timestamp_us=int(t),
                bbox3=BBox3(centroid=tuple(float(c) for c in centre), dim=(length, width, height),
                            rot=tuple(float(r) for r in rot)),
                source=LabelSource.EXTERNAL))
    return obs, n_dropped


def convert(index_path: Path, out_dir: Path, index_2hz_path: Path | None = None, store_type: str = "directory",
            profile: str = "separate-sensors", shutter: ShutterType = ShutterType.GLOBAL,
            ply_cameras_npz: Path | None = None) -> Path:
    """Write the sequence; returns the ``<sequence_id>.json`` path."""
    with open(index_path, "rb") as f:
        index = pickle.load(f)
    index_2hz_path = index_2hz_path or Path(str(index_path).replace("/openscene_sweeps/", "/openscene/"))
    assert index_2hz_path != index_path and index_2hz_path.exists(), f"no 2 Hz index at {index_2hz_path}"
    with open(index_2hz_path, "rb") as f:
        index_2hz = pickle.load(f)
    world_origin = world_origin_of(index_2hz, index)
    if ply_cameras_npz is not None:
        ply_origin = np.load(ply_cameras_npz)["world_origin"]
        assert np.abs(ply_origin - world_origin).max() < 1e-3, (ply_origin, world_origin)
        log.info("world_origin matches %s", ply_cameras_npz)

    seq_id = sequence_id_of(index_path.stem)
    rig_t = np.asarray(index["rig"]["timestamps_us"], np.int64)
    assert (np.diff(rig_t) > 0).all()
    t_start_us, t_end_us = int(rig_t[0]), int(rig_t[-1])
    camera_ids = list(index["cameras"])
    for cam in camera_ids:
        ts = np.array([fr["t_us"] for fr in index["frames"][cam]], np.int64)
        assert (np.diff(ts) > 0).all() and t_start_us <= ts[0] and ts[-1] <= t_end_us, cam

    groups = ComponentGroupAssignments.create(camera_ids=camera_ids, lidar_ids=[], radar_ids=[], point_clouds_ids=[],
                                              camera_labels_ids=[], profile=profile)
    out_path = out_dir / seq_id
    writer = SequenceComponentGroupsWriter(
        output_dir_path=out_path, store_base_name=seq_id, sequence_id=seq_id,
        sequence_timestamp_interval_us=HalfClosedInterval.from_start_end(t_start_us, t_end_us), store_type=store_type,
        generic_meta_data={"source": "openscene/nuplan via instant-nurec PMT index", "index": str(index_path),
                           "index_2hz": str(index_2hz_path), "world_origin_utm": world_origin.tolist(),
                           "shutter": shutter.name})

    # Poses: float64 until the last step; float32 for the dynamic and sensor poses, float64 for world -> world_global.
    poses = writer.register_component_writer(
        PosesComponent.Writer, component_instance_name="default", group_name=groups.poses_component_group,
        generic_meta_data={"calibration_type": "openscene:navsim_cams", "egomotion_type": "nuplan:ego_pose"})
    T_rig_world = np.asarray(index["rig"]["T_ego_world"], np.float64).copy()
    T_rig_world[:, :3, 3] -= world_origin
    poses.store_dynamic_pose(source_frame_id="rig", target_frame_id="world", poses=T_rig_world.astype(np.float32),
                             timestamps_us=rig_t.astype(np.uint64))
    T_world_global = np.eye(4, dtype=np.float64)
    T_world_global[:3, 3] = world_origin
    poses.store_static_pose(source_frame_id="world", target_frame_id="world_global", pose=T_world_global)
    for cam in camera_ids:  # camera -> rig; the index camera frame is OpenCV (+z forward, x right, y down) = NCore's
        poses.store_static_pose(source_frame_id=cam, target_frame_id="rig",
                                pose=np.asarray(index["cameras"][cam]["T_cam_ego"], np.float64).astype(np.float32))

    intrinsics = writer.register_component_writer(
        IntrinsicsComponent.Writer, component_instance_name="default", group_name=groups.intrinsics_component_group)
    for cam in camera_ids:
        intrinsics.store_camera_intrinsics(camera_id=cam,
                                           camera_model_parameters=pinhole_params(index["cameras"][cam]["distortion"],
                                                                                  shutter))

    masks = writer.register_component_writer(  # required by NuRec; no masks in the source
        MasksComponent.Writer, component_instance_name="default", group_name=groups.masks_component_group)
    for cam in camera_ids:
        masks.store_camera_masks(camera_id=cam, mask_images={})

    for cam in camera_ids:
        cam_writer = writer.register_component_writer(
            CameraSensorComponent.Writer, component_instance_name=cam, group_name=groups.camera_component_groups[cam])
        for fr in index["frames"][cam]:
            data = Path(fr["img"]).read_bytes()  # raw distorted JPEG, passed through
            assert data[:2] == b"\xff\xd8", fr["img"]
            t = np.uint64(fr["t_us"])
            cam_writer.store_frame(image_binary_data=data, image_format="jpeg",
                                   frame_timestamps_us=np.array([t, t], dtype=np.uint64), generic_data={},
                                   generic_meta_data={})
        log.info("%s: %d frames", cam, len(index["frames"][cam]))

    cuboids = writer.register_component_writer(
        CuboidsComponent.Writer, component_instance_name="default",
        group_name=groups.cuboid_track_observations_component_group)
    obs, n_dropped = box_observations(index.get("tracks", {}), t_start_us, t_end_us, world_origin)
    cuboids.store_observations(obs)
    log.info("%d box observations of %d tracks (%d outside the sensor coverage)", len(obs),
             len({o.track_id for o in obs}), n_dropped)

    paths = writer.finalize()
    meta_path = out_path / f"{seq_id}.json"
    reader = SequenceComponentGroupsReader(paths)
    with open(meta_path, "w") as f:
        json.dump(reader.get_sequence_meta().to_dict(), f, indent=2)
    log.info("wrote %s", meta_path)
    return meta_path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--index", type=Path, required=True, help="10 Hz openscene_sweeps index pickle of one log")
    ap.add_argument("--out-dir", type=Path, required=True, help="the sequence goes to <out-dir>/<sequence_id>/")
    ap.add_argument("--index-2hz", type=Path, help="2 Hz openscene index of the same log (default: swap the path)")
    ap.add_argument("--ply-cameras-npz", type=Path, help="instant-nurec <log>.cameras.npz; asserts same origin")
    ap.add_argument("--store-type", choices=("directory", "itar"), default="directory")
    ap.add_argument("--profile", choices=("default", "separate-sensors", "separate-all"), default="separate-sensors")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    convert(args.index, args.out_dir, args.index_2hz, args.store_type, args.profile,
            ply_cameras_npz=args.ply_cameras_npz)


if __name__ == "__main__":
    main()
