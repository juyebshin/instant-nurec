# SPDX-License-Identifier: Apache-2.0
"""Partial encoder fine-tuning (KelvinModelConfig.encoder_frozen_blocks / encoder_lora)."""

from __future__ import annotations

import torch

from instant_nurec.config_schema.models import EncoderLoRAConfig, KelvinDAv3EncoderConfig, KelvinModelConfig
from instant_nurec.model.backbone.encoders import KelvinDAv3Encoder
from instant_nurec.model.encoder_tuning import LORA_TARGETS, apply_encoder_tuning


def _encoder(seed: int = 0) -> KelvinDAv3Encoder:
    torch.manual_seed(seed)
    config = KelvinDAv3EncoderConfig(depth=6, n_heads=2, embed_dim=64, aa_start_block_idx=2, take_block_indices=[3, 5])
    return KelvinDAv3Encoder(config, KelvinModelConfig(encoder=config))


def _trainable(encoder: KelvinDAv3Encoder) -> set[str]:
    return {name for name, parameter in encoder.named_parameters() if parameter.requires_grad}


def test_frozen_blocks_freeze_the_stem_and_first_blocks_only() -> None:
    encoder = _encoder()
    apply_encoder_tuning(encoder, frozen_blocks=2, lora=None)
    trainable = _trainable(encoder)
    frozen = {name for name, _ in encoder.named_parameters()} - trainable
    assert frozen == {
        name
        for name, _ in encoder.named_parameters()
        if name.startswith(("patch_embed_img.", "vit.blocks.0.", "vit.blocks.1."))
        or name in {"vit.img_pos_embed", "vit.cls_tokens", "vit.cls_pos_embed"}
    }
    assert any(name.startswith("embed_camera.") for name in trainable)
    assert any(name.startswith("vit.blocks.2.") for name in trainable)


def test_lora_trains_only_the_factors_and_checkpoints_hold_the_merged_weights() -> None:
    tuned = _encoder()
    apply_encoder_tuning(tuned, frozen_blocks=2, lora=EncoderLoRAConfig(rank=4, alpha=8.0))
    trainable = _trainable(tuned)
    assert {n for n in trainable if n.startswith("vit.blocks.")} == {
        f"vit.blocks.{b}.{t}.lora_{f}" for b in range(2, 6) for t in LORA_TARGETS for f in "AB"
    }
    assert any(name.startswith("embed_camera.") for name in trainable)

    x = torch.randn(5, 32)
    plain = _encoder()
    linear = tuned.vit.blocks[3].get_submodule("attn.qkv")
    torch.testing.assert_close(linear(x), plain.vit.blocks[3].get_submodule("attn.qkv")(x))  # B = 0 at start

    with torch.no_grad():
        for block in tuned.vit.blocks[2:]:
            for name in LORA_TARGETS:
                block.get_submodule(name).lora_B.normal_()
    base = linear.weight.detach().clone()
    state = tuned.state_dict()
    assert not torch.equal(state["vit.blocks.3.attn.qkv.weight"], base)

    # a loader that keeps only the keys it knows (KelvinStaticCore) gets the adapted model
    keys = set(plain.state_dict())
    plain.load_state_dict({k: v for k, v in state.items() if k in keys}, strict=True)
    for b in range(2, 6):
        for name in LORA_TARGETS:
            ours, theirs = tuned.vit.blocks[b].get_submodule(name), plain.vit.blocks[b].get_submodule(name)
            x = torch.randn(5, ours.in_features)
            torch.testing.assert_close(theirs(x), ours(x), rtol=1e-5, atol=1e-5)

    # a resume restores the frozen base weight and the factors
    resumed = _encoder(seed=1)
    apply_encoder_tuning(resumed, frozen_blocks=2, lora=EncoderLoRAConfig(rank=4, alpha=8.0))
    resumed.load_state_dict(state, strict=True)
    torch.testing.assert_close(resumed.vit.blocks[3].get_submodule("attn.qkv").weight, base, rtol=0, atol=1e-6)
    torch.testing.assert_close(resumed.vit.blocks[3].get_submodule("attn.qkv")(x[:, :32]), linear(x[:, :32]))
    # a base checkpoint without factors (the released weights) loads as the base
    fresh = _encoder(seed=2)
    apply_encoder_tuning(fresh, frozen_blocks=2, lora=EncoderLoRAConfig(rank=4, alpha=8.0))
    missing = fresh.load_state_dict(_encoder().state_dict(), strict=False).missing_keys
    assert set(missing) == {f"vit.blocks.{b}.{t}.lora_{f}" for b in range(2, 6) for t in LORA_TARGETS for f in "AB"}
    torch.testing.assert_close(fresh.vit.blocks[3].get_submodule("attn.qkv").weight, base)
