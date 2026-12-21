"""Presence-split Gaussian head (KelvinDPTDecoderConfig.presence_split): step-0 equality, gradient routing, the
head-widening init and the static layer's presence field."""

from types import SimpleNamespace

import pytest
import torch

from instant_nurec.config_schema.models import GaussiansActivationConfig, KelvinDPTDecoderConfig, KelvinModelConfig
from instant_nurec.model.activations import GaussianActivations
from instant_nurec.model.backbone.decoders import KelvinDPTDecoder
from instant_nurec.primitives.kelvin_primitive import KelvinStaticLayer
from instant_nurec.training.system import TrainingSystem


def _activations():
    return GaussianActivations(GaussiansActivationConfig())


def test_zero_selection_logit_reproduces_the_released_opacity_exactly():
    act = _activations()
    torch.manual_seed(0)
    released = torch.randn(4, 7, 5, 1) * 3
    opacity, presence = act.opacity_and_presence(released)
    assert presence is None
    split_opacity, split_presence = act.opacity_and_presence(torch.cat([released, torch.zeros_like(released)], -1))
    assert torch.equal(split_opacity, opacity)
    assert torch.equal(split_presence, opacity)


def test_composite_trains_selection_only_and_presence_trains_released_logit_only():
    act = _activations()
    logits = torch.randn(64, 2, requires_grad=True)
    opacity, presence = act.opacity_and_presence(logits)
    (grad_opacity,) = torch.autograd.grad(opacity.sum(), logits, retain_graph=True)
    (grad_presence,) = torch.autograd.grad(presence.sum(), logits)
    assert torch.all(grad_opacity[:, 0] == 0) and torch.all(grad_opacity[:, 1] != 0)
    assert torch.all(grad_presence[:, 1] == 0) and torch.all(grad_presence[:, 0] != 0)


@pytest.mark.parametrize(("split", "rows"), [(False, 8), (True, 9)])
def test_gaussian_head_rows(split, rows):
    decoder = KelvinDPTDecoder(KelvinDPTDecoderConfig(presence_split=split), KelvinModelConfig())
    assert decoder.gaussians_head.fusion_head.after_conv[-1].out_channels == rows
    assert decoder.presence_split is split


def _widen(split, rows):
    system = SimpleNamespace(model=SimpleNamespace(decoder=SimpleNamespace(presence_split=split)),
                             _GAUSSIAN_OUT=TrainingSystem._GAUSSIAN_OUT)
    key = TrainingSystem._GAUSSIAN_OUT
    state = {f"{key}.weight": torch.randn(rows, 32, 1, 1), f"{key}.bias": torch.randn(rows)}
    before = {k: v.clone() for k, v in state.items()}
    TrainingSystem._widen_gaussians_head(system, state)
    return before, state, key


def test_widening_adds_a_zero_selection_row_to_a_released_head():
    before, after, key = _widen(True, 8)
    assert after[f"{key}.weight"].shape == (9, 32, 1, 1) and after[f"{key}.bias"].shape == (9,)
    assert torch.equal(after[f"{key}.weight"][:8], before[f"{key}.weight"])
    assert torch.equal(after[f"{key}.bias"][:8], before[f"{key}.bias"])
    assert torch.all(after[f"{key}.weight"][8] == 0) and after[f"{key}.bias"][8] == 0


@pytest.mark.parametrize(("split", "rows"), [(True, 9), (False, 8)])
def test_widening_leaves_split_heads_and_unsplit_models_alone(split, rows):
    before, after, _ = _widen(split, rows)
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_widening_rejects_other_head_widths():
    with pytest.raises(ValueError, match="7-row"):
        _widen(True, 7)


def _layer(n, presence=True):
    return KelvinStaticLayer(
        positions=torch.randn(n, 3), rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        scales=torch.full((n, 3), 0.1), densities=torch.rand(n, 1), rgb=torch.rand(n, 3),
        presence=torch.rand(n, 1) if presence else None,
    )


def test_presence_follows_mask_concatenate_rigid_transform_and_colour_transform():
    a, b = _layer(5), _layer(3)
    keep = torch.tensor([True, False, True, True, False])
    assert torch.equal(a.mask(keep).presence, a.presence[keep])
    assert torch.equal(KelvinStaticLayer.concatenate([a, b]).presence, torch.cat([a.presence, b.presence]))
    assert KelvinStaticLayer.concatenate([a, _layer(2, presence=False)]).presence is None
    T = torch.eye(4)
    T[:3, 3] = torch.tensor([1.0, 2.0, 3.0])
    assert torch.equal(a.rigid_transform(T).presence, a.presence)
    from instant_nurec.predict.primitive_merge import KelvinPrimitiveMerge

    y = torch.cat([torch.eye(3) * 0.5, torch.full((3, 1), 0.1)], dim=1)
    assert torch.equal(KelvinPrimitiveMerge._color_transform_static(a, y).presence, a.presence)
    with pytest.raises(AssertionError, match="presence"):
        KelvinStaticLayer(positions=a.positions, rotations=a.rotations, scales=a.scales, densities=a.densities,
                          rgb=a.rgb, presence=torch.rand(4, 1))


def test_voxelize_drops_presence():
    pytest.importorskip("torch_scatter")
    assert _layer(16).voxelize(0.5).presence is None


def test_presence_copies_stand_in_for_own_last_copies():
    from instant_nurec.predict.proximity_render import presence_copies

    layer = _layer(6)
    own = presence_copies(layer, 0.0)
    assert torch.equal(own.densities, layer.presence) and torch.equal(own.positions, layer.positions)
    with pytest.raises(ValueError, match="presence"):
        presence_copies(_layer(3, presence=False), 0.0)


def test_presence_copies_are_pruned_by_presence_not_by_the_composite_opacity():
    """A trained selection logit makes a copy transparent in the composite while its presence stays opaque: the
    presence copies keep exactly the copies whose presence clears the threshold."""
    from instant_nurec.predict.proximity_render import presence_copies

    layer = _layer(4)
    layer.densities = torch.tensor([[0.001], [0.9], [0.001], [0.9]])  # composite
    layer.presence = torch.tensor([[0.9], [0.9], [0.001], [0.001]])
    own = presence_copies(layer, 0.01)
    assert torch.equal(own.positions, layer.positions[:2])
    assert torch.equal(own.densities, layer.presence[:2])
