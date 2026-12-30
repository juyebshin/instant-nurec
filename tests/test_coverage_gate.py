"""CPU tests of the coverage-gated merge pieces (instant_nurec/predict/coverage_gate.py): the cell coverage mask, the
source-pixel lookup and the merge's default-off contract. Rendering the kept scene needs gsplat; that path is an
integration run."""

import torch

from instant_nurec.config_schema.predict import PrimitiveMergeConfig
from instant_nurec.predict.coverage_gate import covered_cells, covered_source_mask
from instant_nurec.predict.primitive_merge import KelvinPrimitiveMerge
from instant_nurec.primitives.kelvin_primitive import KelvinInstantNuRecPrimitive, KelvinStaticLayer


def test_covered_cells_judges_each_cell_by_its_mean_and_crops_edge_cells():
    h, w, cell = 5, 6, 4  # cells: rows [0:4], [4:5]; cols [0:4], [4:6]
    target = torch.zeros(h, w, 3)
    rgb = torch.zeros(h, w, 3)
    opacity = torch.ones(h, w)
    rgb[0, 0] = 1.0  # one bad pixel: top-left cell mean error 1/16 = 0.0625
    opacity[4, 4:] = 0.4  # bottom-right edge cell has 2 pixels, both below 0.5
    opacity[0:4, 4:6] = torch.tensor([0.0, 1.0]).repeat(4, 1)  # top-right cell mean opacity 0.5: on the threshold
    out = covered_cells(rgb, opacity, target, cell_px=cell, min_opacity=0.5, max_error=0.0625)
    assert out.shape == (h, w)
    assert out[:4, :4].all()  # error exactly at the threshold counts as covered
    assert out[:4, 4:].all()  # opacity exactly at the threshold counts as covered
    assert out[4, :4].all()  # bottom-left edge cell: 4 pixels, opaque, no error
    assert not out[4, 4:].any()  # bottom-right edge cell averages its own 2 pixels only
    tighter = covered_cells(rgb, opacity, target, cell_px=cell, min_opacity=0.5, max_error=0.06)
    assert not tighter[:4, :4].any() and tighter[4, :4].all()


def test_covered_cells_takes_opacity_with_a_channel_axis():
    rgb = torch.zeros(4, 4, 3)
    a = covered_cells(rgb, torch.full((4, 4), 0.7), rgb, cell_px=2, min_opacity=0.5, max_error=0.1)
    b = covered_cells(rgb, torch.full((4, 4, 1), 0.7), rgb, cell_px=2, min_opacity=0.5, max_error=0.1)
    assert torch.equal(a, b) and a.all()


def _pinhole(f=10.0, cx=5.0, cy=5.0):
    def project(d):
        z = d[:, 2]
        x = torch.floor(f * d[:, 0] / z + cx)
        y = torch.floor(f * d[:, 1] / z + cy)
        return torch.stack([x, y], 1).long(), z > 0

    return project


def test_covered_source_mask_reads_each_gaussian_at_its_source_pixel_in_its_nearest_view():
    centres = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    rotations = torch.eye(3).repeat(2, 1, 1)
    covered = [torch.zeros(10, 10, dtype=torch.bool), torch.zeros(10, 10, dtype=torch.bool)]
    covered[0][5, 5] = True  # view 0: only its centre pixel
    covered[1][:, :5] = True  # view 1: its left half
    origins = torch.tensor([
        [0.0, 0.0, 0.0],  # view 0, straight ahead -> pixel (5, 5): covered
        [0.1, 0.0, 0.0],  # nearest view 0, ray to the right -> pixel (8, 5): not covered
        [10.0, 0.0, 0.0],  # view 1, ray to the left -> pixel (2, 5): covered
        [9.9, 0.0, 0.0],  # nearest view 1, ray behind the camera: not in the image -> not covered
        [10.0, 0.0, 0.0],  # view 1, ray far right -> pixel x 15 outside the 10 px image -> not covered
    ])
    directions = torch.tensor([[0.0, 0.0, 1.0], [0.3, 0.0, 1.0], [-0.3, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 1.0]])
    positions = origins + 7.0 * directions  # the distance along the ray does not matter
    hit = covered_source_mask(positions, origins, centres, rotations, [_pinhole(), _pinhole()], covered)
    assert hit.tolist() == [True, False, True, False, False]


def test_covered_source_mask_uses_the_camera_rotation():
    # camera turned 90 deg about y: its optical axis (camera z) points along world +x
    R = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # camera -> world
    covered = [torch.zeros(10, 10, dtype=torch.bool)]
    covered[0][5, 5] = True
    origins = torch.zeros(2, 3)
    positions = torch.tensor([[4.0, 0.0, 0.0], [0.0, 0.0, 4.0]])  # along the optical axis; along camera -x
    hit = covered_source_mask(positions, origins, origins[:1], R[None], [_pinhole()], covered)
    assert hit.tolist() == [True, False]


def _primitive(n, origins):
    layer = KelvinStaticLayer(
        positions=torch.randn(n, 3), rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        scales=torch.ones(n, 3) * 0.1, densities=torch.full((n, 1), 0.5), rgb=torch.full((n, 3), 0.5),
        source_origins=origins,
    )
    return KelvinInstantNuRecPrimitive(static_layer=layer, dynamic_layers=[], sky_cubemap=torch.zeros(6, 4, 4, 3),
                                       sky_cubemap_mask=None, affine_matrix=torch.eye(3, 4)[None])


def test_coverage_gate_is_off_by_default_and_a_single_chunk_loses_its_source_tags():
    assert PrimitiveMergeConfig().coverage_gate is False
    p = _primitive(3, torch.zeros(3, 3))
    out = KelvinPrimitiveMerge(PrimitiveMergeConfig(coverage_gate=True)).merge_processed_primitives([p], [], None)
    assert out.static_layer.source_origins is None and len(out.static_layer) == 3
    q = _primitive(3, torch.zeros(3, 3))
    kept = KelvinPrimitiveMerge(PrimitiveMergeConfig()).merge_processed_primitives([q], [], None)
    assert kept.static_layer.source_origins is not None  # off: the single-chunk path is untouched
