"""PrimitiveMergeConfig.keep_parked_unmerged: the static Gaussians inside parked boxes skip the voxel merge."""

import numpy as np
import torch

from instant_nurec.config_schema.predict import PrimitiveMergeConfig
from instant_nurec.datasets.tracks import CuboidTracks
from instant_nurec.predict.primitive_merge import KelvinPrimitiveMerge, parked_box_mask
from instant_nurec.primitives.kelvin_primitive import KelvinStaticLayer
from instant_nurec.utils.types import TrackFlags


DIMS = np.array([4.0, 2.0, 1.5], np.float32)
PADDING = torch.tensor([1.0, 1.0, 1.0])  # +0.5 m on each side


def boxes() -> CuboidTracks:
    """A parked box at (10, 0, 0) turned 90 degrees (yaw), with 5 cm of annotation jitter along x between its two
    poses, and a moving box (DYNAMIC) at (0, 10, 0)."""
    def poses(centres: list[tuple[float, float, float]], yaw: float) -> np.ndarray:
        out = np.tile(np.eye(4, dtype=np.float32), (len(centres), 1, 1))
        c, s = np.cos(yaw), np.sin(yaw)
        out[:, 0, 0], out[:, 0, 1], out[:, 1, 0], out[:, 1, 1] = c, -s, s, c
        out[:, :3, 3] = centres
        return out

    t = np.array([0, 100_000], np.int64)
    return CuboidTracks.Factory.from_numpy(
        ["parked", "moving"],
        [poses([(10.0, 0, 0), (10.05, 0, 0)], np.pi / 2), poses([(0, 10.0, 0), (0, 14.0, 0)], 0.0)],
        [t, t], [TrackFlags.NONE, TrackFlags.DYNAMIC], cuboids_dims=[DIMS, DIMS], device=torch.device("cpu"))


def test_parked_box_mask_uses_the_rotated_padded_parked_box_only():
    points = torch.tensor([
        [10.0, 0.0, 0.0],    # parked box centre
        [10.0, 2.4, 0.0],    # along the parked box's length (turned onto y): 2.0 + 0.5 padding
        [12.4, 0.0, 0.0],    # across it (x): 1.0 + 0.5 padding misses ...
        [11.45, 0.0, 0.0],   # ... 1.45 hits
        [11.53, 0.0, 0.0],   # hit only by the second (jittered) pose: 1.55 - 0.05 = 1.50
        [0.0, 10.0, 0.0],    # moving box centre: DYNAMIC, so not parked
        [10.0, 0.0, 1.3],    # above the roof: 0.75 + 0.5 padding
    ])
    assert parked_box_mask(points, boxes(), PADDING).tolist() == [True, True, False, True, True, False, False]
    assert parked_box_mask(points, boxes(), None).tolist() == [True, False, False, False, False, False, False]
    assert parked_box_mask(points, boxes(), PADDING, chunk_size=2).tolist() == parked_box_mask(points, boxes(),
                                                                                                PADDING).tolist()


def test_split_keeps_the_parked_gaussians_out_of_the_merge():
    g = torch.linspace(-0.4, 0.4, 9)
    car = torch.stack(torch.meshgrid(g + 10.0, g, g, indexing="ij"), -1).reshape(-1, 3)  # 729 points, 10 cm apart
    road = torch.stack(torch.meshgrid(g - 20.0, g, g, indexing="ij"), -1).reshape(-1, 3)
    positions = torch.cat([car, road])
    n = len(positions)
    layer = KelvinStaticLayer(positions=positions, rotations=torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1),
                              scales=torch.full((n, 3), 0.02), densities=torch.full((n, 1), 0.9),
                              rgb=torch.rand(n, 3))

    class Primitive:  # the one attribute _split_parked_static reads and writes
        static_layer = layer

    merge = KelvinPrimitiveMerge(PrimitiveMergeConfig(enabled=True, enable_voxelization=True, keep_parked_unmerged=True),
                                 cuboids_dims_padding=PADDING)
    primitive = Primitive()
    parked = merge._split_parked_static(primitive, boxes())
    assert parked is not None and torch.equal(parked.positions, car)
    assert torch.equal(primitive.static_layer.positions, road)
    assert merge._split_parked_static(Primitive(), None) is None  # no tracks: nothing is split off
