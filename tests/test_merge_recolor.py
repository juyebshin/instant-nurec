"""PrimitiveMergeConfig.recolor_static_layer: the merge maps each chunk's static colours into the reference chunk's
affine with the same Y_i^-1 it applies to the dynamic layers and the sky; the PLY export keeps such colours."""

import numpy as np
import point_cloud_utils as pcu
import pytest
import torch

import instant_nurec.predict.primitive_merge as pm

from instant_nurec.config_schema.predict import PrimitiveMergeConfig
from instant_nurec.predict.export_ply import PLYExportGaussians
from instant_nurec.primitives.kelvin_primitive import KelvinDynamicLayer, KelvinInstantNuRecPrimitive, KelvinStaticLayer


def affine(m: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """(3, 4) affine ``m`` applied to colours (n, 3)."""
    return c @ m[:3, :3].T + m[:3, 3]


def chunk(rgb: torch.Tensor, affines: torch.Tensor, x: float) -> KelvinInstantNuRecPrimitive:
    n = len(rgb)
    quat = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(n, 4).contiguous()
    static = KelvinStaticLayer(positions=torch.full((n, 3), x), densities=torch.full((n, 1), 0.5), rotations=quat,
                               scales=torch.full((n, 3), 0.1), rgb=rgb.clone())
    dynamic = KelvinDynamicLayer(rotations=quat, scales=torch.full((n, 3), 0.1), rgb=rgb.clone(),
                                 max_densities=torch.full((n, 1), 0.5), keyframe_positions=torch.zeros(n, 3, 3),
                                 keyframe_timestamps_us=torch.tensor([[0.0, 1.0, 2.0]]).expand(n, 3).contiguous())
    return KelvinInstantNuRecPrimitive(static_layer=static, dynamic_layers=[dynamic],
                                       sky_cubemap=torch.zeros(6, 4, 4, 3), affine_matrix=affines)


@pytest.mark.parametrize("recolor", [False, True])
def test_static_colours_follow_the_merged_affine(monkeypatch, recolor):
    g = torch.Generator().manual_seed(0)
    a0 = torch.cat([torch.eye(3).expand(2, 3, 3) + 0.1 * torch.randn(2, 3, 3, generator=g),
                    0.05 * torch.randn(2, 3, 1, generator=g)], dim=2)  # chunk 0: two cameras' ISP affines
    # chunk 1 = chunk 0's ISP after a colour shift G (gain + offset), so Y_1^-1 = G exactly
    G = torch.cat([torch.diag(torch.tensor([1.3, 0.9, 1.1])), torch.tensor([[0.05], [-0.02], [0.1]])], dim=1)
    a1 = torch.cat([a0[:, :, :3] @ G[:, :3], a0[:, :, :3] @ G[:, 3:] + a0[:, :, 3:]], dim=2)
    rgb0, rgb1 = torch.rand(5, 3, generator=g), torch.rand(4, 3, generator=g)
    # ownership needs a batch with camera frusta; every Gaussian is owned here, so only the colour path runs
    monkeypatch.setattr(pm, "build_world_camera_frustums", lambda *args: None)
    monkeypatch.setattr(pm, "compute_frustum_ownership_mask", lambda b, pos, *args: torch.ones(len(pos), dtype=bool))

    merger = pm.KelvinPrimitiveMerge(PrimitiveMergeConfig(recolor_static_layer=recolor))
    merged = merger.merge_processed_primitives([chunk(rgb0, a0, 0.0), chunk(rgb1, a1, 1.0)], [], None)

    static, dynamic = merged.static_layer.rgb, merged.dynamic_layers[0].rgb
    torch.testing.assert_close(merged.affine_matrix, a0)
    torch.testing.assert_close(dynamic[5:], affine(G, rgb1), atol=1e-5, rtol=1e-5)  # the released recolour
    torch.testing.assert_close(static[:5], rgb0, atol=1e-5, rtol=1e-5)  # the reference chunk is untouched
    if recolor:
        torch.testing.assert_close(static, dynamic)
        for k in range(2):  # each camera renders chunk 1's static Gaussians as chunk 1's own affine did
            torch.testing.assert_close(affine(merged.affine_matrix[k], static[5:]), affine(a1[k], rgb1),
                                       atol=1e-5, rtol=1e-5)
    else:
        torch.testing.assert_close(static[5:], rgb1)  # released: chunk 1's static colours are left as predicted


def test_ply_export_keeps_colours_outside_unit_range(tmp_path):
    """Recoloured static Gaussians can leave [0, 1]: f_dc stores them exactly, the vertex colour is clamped."""
    rgb = torch.tensor([[-0.2, 0.5, 1.3], [0.1, 1.0, 0.0]])
    n = len(rgb)
    PLYExportGaussians(positions=torch.zeros(n, 3), rotations=torch.tensor([[1.0, 0, 0, 0]]).expand(n, 4),
                       scales=torch.full((n, 3), 0.1), densities=torch.full((n, 1), 0.5), rgb=rgb
                       ).export(tmp_path / "s.ply")
    mesh = pcu.TriangleMesh(str(tmp_path / "s.ply"))
    f_dc = np.stack([mesh.vertex_data.custom_attributes[f"f_dc_{i}"] for i in range(3)], -1)
    np.testing.assert_allclose(f_dc * 0.28209479177387814 + 0.5, rgb.numpy(), atol=1e-6)  # SH degree-0 inverse
    np.testing.assert_array_equal(mesh.vertex_data.colors[:, :3], [[0, 127, 255], [25, 255, 0]])
