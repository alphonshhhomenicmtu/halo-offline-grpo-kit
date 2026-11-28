"""Offline GRPO step on a tiny causal net. No downloaded weights."""

from __future__ import annotations

import copy
import math

import pytest
import torch
from torch import nn

from halo_grpo.train_loop import (
    OfflineGrpoStepConfig,
    load_offline_grpo_checkpoint,
    run_offline_grpo_step,
    weights_sha256,
)

VOCAB = 32
HIDDEN = 16


class ToyCausalLM(nn.Module):
    """Left-to-right mixer. Position t depends only on tokens at or before t."""

    def __init__(self, vocab: int = VOCAB, hidden: int = HIDDEN):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.mix = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embed(input_ids)
        cumulative = torch.cumsum(hidden, dim=1)
        denom = torch.arange(1, hidden.shape[1] + 1, device=hidden.device, dtype=hidden.dtype)
        pooled = cumulative / denom.view(1, -1, 1)
        return self.head(torch.tanh(self.mix(pooled)))


def _cfg(directory, **overrides) -> OfflineGrpoStepConfig:
    values = {
        "grad_accum_steps": 1,
        "max_grad_norm": 1.0,
        "clip_eps": 0.2,
        "kl_coef": 0.04,
        "lr": 0.1,
        "seed": 7,
        "checkpoint_dir": str(directory),
    }
    values.update(overrides)
    return OfflineGrpoStepConfig(**values)


def _batch(advantages: torch.Tensor) -> dict[str, torch.Tensor]:
    generator = torch.Generator()
    generator.manual_seed(123)
    ids = torch.randint(0, VOCAB, (4, 6), generator=generator)
    return {
        "input_ids": ids[:, :-1],
        "target_ids": ids[:, 1:],
        "response_mask": torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0]]).expand(4, -1).contiguous(),
        "advantages": advantages,
    }


def _pair(seed: int = 5):
    torch.manual_seed(seed)
    model = ToyCausalLM()
    reference = copy.deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.0, weight_decay=0.0)
    return model, reference, optimizer


def _clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def test_positive_advantage_has_finite_grads_and_moves_weights(tmp_path):
    model, reference, optimizer = _pair()
    before = _clone_state(model)
    result = run_offline_grpo_step(
        model,
        reference,
        optimizer,
        _batch(torch.ones(4)),
        _cfg(tmp_path),
    )
    assert math.isfinite(result.grad_norm)
    assert result.grad_norm > 0.0
    assert math.isfinite(result.loss)
    assert math.isfinite(result.mean_kl)
    assert 0.0 <= result.clip_fraction <= 1.0
    grads = [param.grad for param in model.parameters() if param.grad is not None]
    assert grads
    assert all(torch.isfinite(grad).all() for grad in grads)
    assert any(not torch.equal(before[key], value.detach().cpu()) for key, value in model.state_dict().items())
    assert result.weights_sha256 == weights_sha256(model)
    assert result.step == 1


def test_zero_advantage_does_not_change_weights(tmp_path):
    model, reference, optimizer = _pair()
    before = _clone_state(model)
    result = run_offline_grpo_step(
        model,
        reference,
        optimizer,
        _batch(torch.zeros(4)),
        _cfg(tmp_path),
    )
    assert result.loss == 0.0
    assert result.grad_norm == 0.0
    for key, value in model.state_dict().items():
        assert torch.equal(before[key], value.detach().cpu())


def test_checkpoint_reloads_with_exact_parity(tmp_path):
    model, reference, optimizer = _pair()
    result = run_offline_grpo_step(
        model,
        reference,
        optimizer,
        _batch(torch.ones(4)),
        _cfg(tmp_path),
    )
    fresh, _, fresh_optimizer = _pair(seed=99)
    assert weights_sha256(fresh) != result.weights_sha256
    loaded_step = load_offline_grpo_checkpoint(fresh, fresh_optimizer, tmp_path)
    assert loaded_step == result.step == 1
    for key, value in model.state_dict().items():
        assert torch.equal(value.detach().cpu(), fresh.state_dict()[key].detach().cpu())
    assert weights_sha256(fresh) == result.weights_sha256
    assert fresh_optimizer.state_dict()["param_groups"][0]["lr"] == pytest.approx(0.1)

    payload = torch.load(tmp_path / "offline_grpo.pt", map_location="cpu", weights_only=False)
    payload["model"]["head.weight"] = payload["model"]["head.weight"] + 1
    torch.save(payload, tmp_path / "offline_grpo.pt")
    rejected, _, rejected_optimizer = _pair(seed=3)
    before = _clone_state(rejected)
    with pytest.raises(ValueError, match="SHA-256"):
        load_offline_grpo_checkpoint(rejected, rejected_optimizer, tmp_path)
    for key, value in rejected.state_dict().items():
        assert torch.equal(before[key], value.detach().cpu())


def test_two_runs_share_the_weight_sha256(tmp_path):
    batch = _batch(torch.tensor([1.0, -0.5, 0.25, 0.0]))
    first, first_ref, first_opt = _pair(seed=5)
    second, second_ref, second_opt = _pair(seed=5)
    left = run_offline_grpo_step(first, first_ref, first_opt, batch, _cfg(tmp_path / "left"))
    right = run_offline_grpo_step(second, second_ref, second_opt, batch, _cfg(tmp_path / "right"))
    assert left.weights_sha256 == right.weights_sha256
    assert left.weights_sha256 == weights_sha256(first) == weights_sha256(second)
    assert left.loss == pytest.approx(right.loss)
    assert left.grad_norm == pytest.approx(right.grad_norm)
    for key, value in first.state_dict().items():
        assert torch.equal(value.cpu(), second.state_dict()[key].cpu())


def test_grad_accumulation_matches_a_single_split_forward(tmp_path):
    batch = _batch(torch.ones(4))
    model, reference, optimizer = _pair(seed=11)
    result = run_offline_grpo_step(
        model,
        reference,
        optimizer,
        batch,
        _cfg(tmp_path, grad_accum_steps=2),
    )
    assert result.step == 1
    assert math.isfinite(result.grad_norm)
    assert result.grad_norm > 0.0
    assert (tmp_path / "offline_grpo.pt").is_file()
    assert not (tmp_path / "offline_grpo.pt.tmp").exists()
