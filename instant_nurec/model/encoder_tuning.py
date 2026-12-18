# SPDX-License-Identifier: Apache-2.0
"""Partial encoder fine-tuning (``KelvinModelConfig.encoder_frozen_blocks`` / ``encoder_lora``): freeze the encoder
stem and its first blocks, and adapt later blocks with LoRA.

LoRA factors live on the ``nn.Linear`` itself (``<linear>.lora_A`` / ``lora_B``) and act through a forward hook, so
the base ``weight`` key is unchanged. ``state_dict`` writes the merged weight ``W + scale * B @ A`` under ``weight``,
so a loader that keeps only the keys it knows (``KelvinStaticCore``, ``strict=True`` on a filtered dict) loads the
adapted model. Loading a dict that carries the factors subtracts them again, so a resume restores the frozen base.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from torch import nn

from instant_nurec.config_schema.models import EncoderLoRAConfig


LORA_TARGETS = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")


def _lora_forward(module: nn.Linear, args: tuple, output: torch.Tensor) -> torch.Tensor:
    return output + module.lora_scale * F.linear(F.linear(args[0], module.lora_A), module.lora_B)


def _lora_delta(module: nn.Linear, lora_A: torch.Tensor, lora_B: torch.Tensor) -> torch.Tensor:
    return module.lora_scale * (lora_B.float() @ lora_A.float())


def _merge_on_save(module: nn.Linear, state_dict: dict, prefix: str, local_metadata: dict) -> None:
    key = prefix + "weight"
    weight = state_dict[key]
    merged = weight.detach().float() + _lora_delta(module, module.lora_A.detach(), module.lora_B.detach())
    state_dict[key] = merged.to(weight.dtype)


def _unmerge_on_load(module: nn.Linear, state_dict: dict, prefix: str, *args) -> None:
    keys = [prefix + name for name in ("weight", "lora_A", "lora_B")]
    if all(key in state_dict for key in keys):  # without the factors the weight is a base weight (e.g. released)
        weight, lora_A, lora_B = (state_dict[key] for key in keys)
        state_dict[keys[0]] = (weight.float() - _lora_delta(module, lora_A, lora_B)).to(weight.dtype)


def _attach_lora(linear: nn.Linear, rank: int, alpha: float) -> None:
    linear.lora_A = nn.Parameter(torch.empty(rank, linear.in_features, device=linear.weight.device))
    nn.init.kaiming_uniform_(linear.lora_A, a=math.sqrt(5))
    linear.lora_B = nn.Parameter(torch.zeros(linear.out_features, rank, device=linear.weight.device))
    linear.lora_scale = alpha / rank
    linear.register_forward_hook(_lora_forward)
    linear._register_state_dict_hook(_merge_on_save)
    linear.register_load_state_dict_pre_hook(_unmerge_on_load)


def apply_encoder_tuning(encoder: nn.Module, frozen_blocks: int, lora: EncoderLoRAConfig | None) -> None:
    """Freeze ``encoder``'s stem and first ``frozen_blocks`` blocks; with ``lora``, freeze every later block's base
    parameters and give its linears trainable LoRA factors. The camera encoder and the output norm are untouched."""
    blocks = encoder.vit.blocks
    if frozen_blocks > len(blocks):
        raise ValueError(f"encoder_frozen_blocks={frozen_blocks} exceeds the encoder depth {len(blocks)}")
    if lora is not None and frozen_blocks == len(blocks):
        raise ValueError("encoder_lora needs at least one block after encoder_frozen_blocks")
    if frozen_blocks > 0:
        stem = [*encoder.patch_embed_img.parameters(), encoder.vit.img_pos_embed, encoder.vit.cls_tokens]
        stem.append(encoder.vit.cls_pos_embed)
        for parameter in stem + [p for block in blocks[:frozen_blocks] for p in block.parameters()]:
            parameter.requires_grad = False
    if lora is not None:
        for block in blocks[frozen_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = False
            for name in LORA_TARGETS:
                _attach_lora(block.get_submodule(name), lora.rank, lora.alpha)
