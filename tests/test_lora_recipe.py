"""Tiny CPU toy model for the pure-PyTorch LoRA recipe. No network and no secrets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from halo_grpo.lora_recipe import (
    ADAPTER_CONFIG_NAME,
    ADAPTER_MANIFEST_NAME,
    ADAPTER_WEIGHTS_NAME,
    HALO_CAUSAL_LM_TARGETS,
    LoRALinear,
    LoraRecipeError,
    export_lora_adapter,
    inject_lora_adapters,
    load_lora_adapter,
)

TARGETS = ("q_proj", "v_proj")
RANK = 2
ALPHA = 4.0


class ToyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(4, 6)
        self.v_proj = nn.Linear(4, 6, bias=False)
        self.skip = nn.Linear(4, 6)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.q_proj(inputs) + self.v_proj(inputs)


def _fresh() -> ToyBlock:
    torch.manual_seed(5)
    return ToyBlock()


def test_initial_delta_is_exact_zero_and_b_is_zero():
    torch.manual_seed(5)
    model = ToyBlock()
    reference = ToyBlock()
    reference.load_state_dict({name: value.clone() for name, value in model.state_dict().items()})
    inputs = torch.tensor([[1.0, -2.0, 0.5, 3.0], [0.0, 1.0, -1.0, 2.0]])
    report = inject_lora_adapters(model, TARGETS, RANK, ALPHA, seed=11, init="kaiming")

    assert isinstance(model.q_proj, LoRALinear)
    assert isinstance(model.v_proj, LoRALinear)
    assert isinstance(model.skip, nn.Linear)
    assert torch.equal(model.q_proj.lora_B, torch.zeros_like(model.q_proj.lora_B))
    assert torch.equal(model.v_proj.lora_B, torch.zeros_like(model.v_proj.lora_B))
    assert model.q_proj.scaling == ALPHA / RANK
    assert torch.equal(model(inputs), reference(inputs))
    assert report.modules == ("q_proj", "v_proj")
    assert report.trainable_params == 40
    assert report.total_params == 124
    assert report.trainable_params == sum(param.numel() for param in model.parameters() if param.requires_grad)
    assert report.total_params == sum(param.numel() for param in model.parameters())
    assert model.q_proj.weight.requires_grad is False
    assert model.v_proj.weight.requires_grad is False
    assert model.skip.weight.requires_grad is False
    assert model.q_proj.lora_A.requires_grad is True
    assert model.q_proj.lora_B.requires_grad is True


def test_kaiming_and_gaussian_inits_are_seedable():
    torch.manual_seed(1)
    first = _fresh()
    second = _fresh()
    gaussian = _fresh()
    inject_lora_adapters(first, TARGETS, RANK, ALPHA, seed=21, init="kaiming")
    inject_lora_adapters(second, TARGETS, RANK, ALPHA, seed=21, init="kaiming")
    inject_lora_adapters(gaussian, TARGETS, RANK, ALPHA, seed=21, init="gaussian")
    other = _fresh()
    inject_lora_adapters(other, TARGETS, RANK, ALPHA, seed=22, init="kaiming")

    assert torch.equal(first.q_proj.lora_A, second.q_proj.lora_A)
    assert torch.equal(first.v_proj.lora_A, second.v_proj.lora_A)
    assert not torch.equal(first.q_proj.lora_A, other.q_proj.lora_A)
    assert not torch.equal(first.q_proj.lora_A, gaussian.q_proj.lora_A)
    assert torch.count_nonzero(gaussian.q_proj.lora_B) == 0


def test_forward_matches_scaled_low_rank_formula():
    model = _fresh()
    inject_lora_adapters(model, TARGETS, RANK, ALPHA, seed=3)
    layer = model.q_proj
    with torch.no_grad():
        layer.lora_A.copy_(torch.tensor([[0.25, 0.0, -0.5, 1.0], [0.0, 0.5, 0.25, -1.0]]))
        layer.lora_B.copy_(torch.tensor([[0.1, 0.0], [0.0, -0.2], [0.3, 0.1], [-0.1, 0.2], [0.0, 0.4], [0.2, -0.3]]))
    inputs = torch.tensor([[1.0, 2.0, -1.0, 0.5]])
    base = F.linear(inputs, layer.weight, layer.bias)
    delta = F.linear(F.linear(inputs, layer.lora_A), layer.lora_B) * (ALPHA / RANK)
    assert torch.equal(layer(inputs), base + delta)


def test_inject_rejects_unknown_targets_and_a_second_pass():
    model = _fresh()
    with pytest.raises(LoraRecipeError, match="not found"):
        inject_lora_adapters(model, ("q_proj", "missing_proj"), RANK, ALPHA)
    with pytest.raises(LoraRecipeError, match="r must be"):
        inject_lora_adapters(model, TARGETS, 0, ALPHA)
    inject_lora_adapters(model, TARGETS, RANK, ALPHA, seed=1)
    with pytest.raises(LoraRecipeError, match="already has LoRA"):
        inject_lora_adapters(model, TARGETS, RANK, ALPHA, seed=1)


def test_export_and_reload_have_exact_output_parity(tmp_path: Path):
    torch.manual_seed(5)
    model = ToyBlock()
    inputs = torch.randn(3, 4)
    inject_lora_adapters(model, TARGETS, RANK, ALPHA, seed=9, init="gaussian")
    with torch.no_grad():
        model.q_proj.lora_B.normal_(0.0, 0.05)
        model.v_proj.lora_A.add_(0.125)
    expected = model(inputs).clone()
    out_dir = tmp_path / "adapter"
    export_lora_adapter(model, out_dir, "Qwen/Qwen3-4B-Instruct-2507", RANK, ALPHA, TARGETS)

    config = json.loads((out_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    weights = torch.load(out_dir / ADAPTER_WEIGHTS_NAME, map_location="cpu", weights_only=True)
    manifest = json.loads((out_dir / ADAPTER_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert config["peft_type"] == "LORA"
    assert config["base_model_name_or_path"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert config["r"] == RANK
    assert config["lora_alpha"] == ALPHA
    assert config["lora_dropout"] == 0.0
    assert config["target_modules"] == ["q_proj", "v_proj"]
    assert config["use_rslora"] is False
    assert set(weights) == {
        "base_model.model.q_proj.lora_A.weight",
        "base_model.model.q_proj.lora_B.weight",
        "base_model.model.v_proj.lora_A.weight",
        "base_model.model.v_proj.lora_B.weight",
    }
    assert all(key.endswith(".lora_A.weight") or key.endswith(".lora_B.weight") for key in weights)
    for entry in manifest["files"]:
        digest = hashlib.sha256((out_dir / entry["name"]).read_bytes()).hexdigest()
        assert digest == entry["sha256"]

    torch.manual_seed(5)
    restored = ToyBlock()
    loaded = load_lora_adapter(restored, out_dir)
    assert loaded.trainable_params == 40
    assert loaded.modules == ("q_proj", "v_proj")
    assert torch.equal(restored(inputs), expected)
    assert torch.equal(restored.q_proj.lora_A, model.q_proj.lora_A.detach().cpu())
    assert torch.equal(restored.q_proj.lora_B, model.q_proj.lora_B.detach().cpu())


def test_tampered_weights_and_secret_model_name_are_rejected(tmp_path: Path):
    model = _fresh()
    inject_lora_adapters(model, TARGETS, RANK, ALPHA, seed=4)
    out_dir = tmp_path / "adapter"
    export_lora_adapter(model, out_dir, "toy-base", RANK, ALPHA, TARGETS)
    weight_path = out_dir / ADAPTER_WEIGHTS_NAME
    blob = bytearray(weight_path.read_bytes())
    blob[-1] ^= 0xFF
    weight_path.write_bytes(blob)
    with pytest.raises(LoraRecipeError, match="sha256"):
        load_lora_adapter(_fresh(), out_dir)

    fresh = _fresh()
    inject_lora_adapters(fresh, TARGETS, RANK, ALPHA, seed=4)
    with pytest.raises(LoraRecipeError, match="secret-shaped"):
        export_lora_adapter(fresh, tmp_path / "secret", "sk-proj-abcdef1234567890", RANK, ALPHA, TARGETS)


def test_shipped_target_names_cover_the_qwen_recipe():
    assert HALO_CAUSAL_LM_TARGETS == (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
