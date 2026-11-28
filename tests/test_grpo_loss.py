"""Clipped GRPO loss, Schulman k3, and masked log-softmax."""

from __future__ import annotations

import math

import pytest
import torch

from halo_grpo.grpo_loss import (
    clipped_grpo_loss,
    masked_log_probs_from_logits,
    schulman_k3_kl,
)

CLIP = 0.2


def test_log_probs_match_log_softmax_on_response_tokens():
    logits = torch.tensor(
        [[[2.0, 0.5, -1.0], [4.0, -2.0, 0.25]], [[0.0, 0.0, 0.0], [1.0, 3.0, -4.0]]],
        dtype=torch.float32,
    )
    target_ids = torch.tensor([[0, 2], [1, 1]], dtype=torch.long)
    response_mask = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    got = masked_log_probs_from_logits(logits, target_ids, response_mask)
    full = torch.log_softmax(logits, dim=-1)
    expected = full.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    assert got.shape == (2, 2)
    assert got.dtype == torch.float32
    assert got[0, 0].item() == pytest.approx(expected[0, 0].item())
    assert got[1, 1].item() == pytest.approx(expected[1, 1].item())
    assert got[0, 1].item() == 0.0
    assert got[1, 0].item() == 0.0


def test_log_probs_skip_non_response_rows():
    logits = torch.zeros(1, 2, 3, dtype=torch.float32)
    logits[0, 0] = torch.tensor([float("nan"), 0.0, 0.0])
    target_ids = torch.tensor([[0, 1]], dtype=torch.long)
    response_mask = torch.tensor([[0.0, 1.0]])
    got = masked_log_probs_from_logits(logits, target_ids, response_mask)
    assert torch.isfinite(got).all()
    assert got[0, 0].item() == 0.0
    assert got[0, 1].item() == pytest.approx(math.log(1.0 / 3.0))


def test_log_probs_stay_finite_on_large_logits():
    logits = torch.tensor([[[1000.0, 0.0, -1000.0]]], dtype=torch.float32)
    target_ids = torch.tensor([[0]], dtype=torch.long)
    response_mask = torch.ones(1, 1)
    got = masked_log_probs_from_logits(logits, target_ids, response_mask)
    assert torch.isfinite(got).all()
    assert got.item() == pytest.approx(0.0, abs=1e-6)


def test_log_probs_empty_mask_is_zero():
    logits = torch.randn(2, 4, 6)
    target_ids = torch.zeros(2, 4, dtype=torch.long)
    got = masked_log_probs_from_logits(logits, target_ids, torch.zeros(2, 4))
    assert torch.isfinite(got).all()
    assert torch.count_nonzero(got).item() == 0


def test_log_probs_reject_a_bad_target():
    logits = torch.zeros(1, 1, 4)
    with pytest.raises(ValueError, match="vocab"):
        masked_log_probs_from_logits(
            logits,
            torch.tensor([[7]], dtype=torch.long),
            torch.ones(1, 1),
        )


def test_schulman_k3_is_zero_when_policy_matches_ref():
    policy = torch.randn(3, 5)
    mask = torch.randint(0, 2, (3, 5)).float()
    mask[0, 0] = 1.0
    got = schulman_k3_kl(policy, policy.clone(), mask)
    assert got.ndim == 0
    assert got.item() == 0.0


def test_schulman_k3_matches_the_clamped_formula_and_stays_nonnegative():
    policy = torch.tensor([[0.0, 0.4, -0.2]])
    ref = torch.tensor([[0.3, -0.1, 1.5]])
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    got = schulman_k3_kl(policy, ref, mask)
    ratios = (ref - policy).clamp(-20, 20)
    token = torch.exp(ratios) - ratios - 1
    expected = token[0, :2].mean()
    assert got.item() == pytest.approx(expected.item())
    assert got.item() > 0.0

    overflow = schulman_k3_kl(torch.zeros(1, 1), torch.full((1, 1), 100.0), torch.ones(1, 1))
    clamped = math.exp(20.0) - 20.0 - 1.0
    assert math.isfinite(overflow.item())
    assert overflow.item() == pytest.approx(clamped)
    assert overflow.item() > 0.0


def test_schulman_k3_empty_mask_is_zero():
    got = schulman_k3_kl(torch.randn(2, 3), torch.randn(2, 3), torch.zeros(2, 3))
    assert got.item() == 0.0
    assert math.isfinite(got.item())


def test_zero_advantage_group_has_exact_zero_loss():
    policy = torch.randn(2, 4, requires_grad=True)
    old = torch.randn(2, 4)
    ref = torch.randn(2, 4)
    mask = torch.ones(2, 4)
    out = clipped_grpo_loss(policy, old, ref, torch.zeros(2), mask, clip_eps=CLIP, kl_coef=0.04)
    assert out.loss.item() == 0.0
    assert torch.isfinite(out.mean_kl)
    assert out.mean_kl.item() >= 0.0
    assert 0.0 <= out.clip_fraction.item() <= 1.0
    out.loss.backward()
    assert torch.isfinite(policy.grad).all()
    assert policy.grad.abs().sum().item() == 0.0


def test_empty_mask_loss_is_finite_zero():
    policy = torch.randn(2, 3, requires_grad=True)
    other = torch.randn(2, 3)
    out = clipped_grpo_loss(
        policy,
        other,
        other,
        torch.ones(2, 3),
        torch.zeros(2, 3),
        kl_coef=0.04,
    )
    assert out.loss.item() == 0.0
    assert out.clip_fraction.item() == 0.0
    assert out.mean_kl.item() == 0.0
    out.loss.backward()
    assert torch.isfinite(policy.grad).all()
    assert policy.grad.abs().sum().item() == 0.0


def test_positive_advantage_clips_large_ratios():
    old = torch.zeros(1, 2)
    advantages = torch.ones(1, 2)
    mask = torch.ones(1, 2)
    ref = old
    near = clipped_grpo_loss(
        torch.full((1, 2), 5.0),
        old,
        ref,
        advantages,
        mask,
        clip_eps=CLIP,
        kl_coef=0.0,
    )
    farther = clipped_grpo_loss(
        torch.full((1, 2), 12.0),
        old,
        ref,
        advantages,
        mask,
        clip_eps=CLIP,
        kl_coef=0.0,
    )
    assert near.loss.item() == pytest.approx(-(1.0 + CLIP))
    assert farther.loss.item() == pytest.approx(-(1.0 + CLIP))
    assert near.clip_fraction.item() == 1.0
    assert farther.clip_fraction.item() == 1.0

    interior = clipped_grpo_loss(
        torch.zeros(1, 2),
        old,
        ref,
        advantages,
        mask,
        clip_eps=CLIP,
        kl_coef=0.0,
    )
    assert interior.loss.item() == pytest.approx(-1.0)
    assert interior.clip_fraction.item() == 0.0


def test_negative_advantage_clips_only_the_low_side():
    old = torch.zeros(1, 1)
    mask = torch.ones(1, 1)
    low = clipped_grpo_loss(
        torch.full((1, 1), -8.0),
        old,
        old,
        torch.tensor([[-1.0]]),
        mask,
        clip_eps=CLIP,
        kl_coef=0.0,
    )
    assert low.loss.item() == pytest.approx(1.0 - CLIP)
    assert low.clip_fraction.item() == 1.0

    high = clipped_grpo_loss(
        torch.full((1, 1), math.log(10.0)),
        old,
        old,
        torch.tensor([[-1.0]]),
        mask,
        clip_eps=CLIP,
        kl_coef=0.0,
    )
    assert high.loss.item() == pytest.approx(10.0, rel=1e-5)
    assert high.clip_fraction.item() == 1.0


def test_kl_coef_adds_the_masked_mean_kl():
    policy = torch.tensor([[0.0, 1.0]])
    old = torch.zeros(1, 2)
    ref = torch.tensor([[0.5, -0.25]])
    advantages = torch.tensor([[1.0, 2.0]])
    mask = torch.tensor([[1.0, 0.0]])
    plain = clipped_grpo_loss(policy, old, ref, advantages, mask, clip_eps=CLIP, kl_coef=0.0)
    penalized = clipped_grpo_loss(policy, old, ref, advantages, mask, clip_eps=CLIP, kl_coef=0.04)
    assert penalized.mean_kl.item() == pytest.approx(schulman_k3_kl(policy, ref, mask).item())
    assert penalized.loss.item() == pytest.approx(plain.loss.item() + 0.04 * penalized.mean_kl.item())
    assert penalized.mean_kl.item() > 0.0


def test_a_single_zero_token_does_not_zero_the_group():
    policy = torch.zeros(1, 2, requires_grad=True)
    mask = torch.ones(1, 2)
    out = clipped_grpo_loss(
        policy,
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        torch.tensor([[0.0, 1.0]]),
        mask,
        kl_coef=0.0,
    )
    assert out.loss.item() == pytest.approx(-0.5)
    out.loss.backward()
    assert policy.grad[0, 1].item() == pytest.approx(-0.5)
    assert policy.grad[0, 0].item() == pytest.approx(0.0)


def test_gradients_through_logits_are_finite_and_respect_the_mask():
    torch.manual_seed(4)
    logits = torch.randn(2, 3, 7, requires_grad=True)
    target_ids = torch.randint(0, 7, (2, 3))
    response_mask = torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    policy = masked_log_probs_from_logits(logits, target_ids, response_mask)
    old = policy.detach()
    ref = old
    advantages = torch.tensor([0.5, -0.25])
    out = clipped_grpo_loss(policy, old, ref, advantages, response_mask, clip_eps=CLIP, kl_coef=0.04)
    assert torch.isfinite(out.loss)
    assert torch.isfinite(out.clip_fraction)
    assert torch.isfinite(out.mean_kl)
    assert out.mean_kl.item() == 0.0
    out.loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum().item() > 0.0
    assert logits.grad[0, 0].abs().sum().item() == 0.0
    assert logits.grad[1, 1].abs().sum().item() == 0.0
    assert logits.grad[0, 1].abs().sum().item() > 0.0


def test_clipped_upper_ratio_blocks_the_policy_gradient():
    policy = torch.tensor([[4.0]], requires_grad=True)
    out = clipped_grpo_loss(
        policy,
        torch.zeros(1, 1),
        torch.zeros(1, 1),
        torch.ones(1, 1),
        torch.ones(1, 1),
        clip_eps=CLIP,
        kl_coef=0.0,
    )
    assert out.loss.item() == pytest.approx(-(1.0 + CLIP))
    out.loss.backward()
    assert policy.grad.item() == pytest.approx(0.0)
