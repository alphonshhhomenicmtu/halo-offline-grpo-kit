"""Clipped GRPO surrogate and Schulman k3 KL, in plain PyTorch.

The arithmetic is the same on CUDA and ROCm. Nothing here imports Unsloth,
reads the environment, or calls the network. Log-ratios are clamped to
[-20, 20] before ``exp`` so a large ratio stays finite.

A zero-advantage group is a masked advantage vector that sums to zero in
absolute value. Its loss is exactly 0. An empty response mask is the same
outcome. ``mean_kl`` and ``clip_fraction`` stay available as diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

_LOG_RATIO_CLAMP = 20.0


@dataclass(frozen=True)
class GRPOLossOutput:
    """Scalar loss plus the two diagnostics a training step should log."""

    loss: torch.Tensor
    clip_fraction: torch.Tensor
    mean_kl: torch.Tensor


def masked_log_probs_from_logits(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Gather log p(target) with log-softmax on response rows only.

    ``logits`` is [batch, time, vocab], ``target_ids`` is long [batch, time],
    and ``response_mask`` is [batch, time]. Positions outside the mask are 0
    and do not enter the softmax. The returned tensor is float32.
    """

    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, time, vocab]")
    batch, time, vocab = logits.shape
    _same_time_shape("target_ids", target_ids, batch, time)
    _same_time_shape("response_mask", response_mask, batch, time)
    if target_ids.dtype != torch.long:
        raise ValueError("target_ids must be torch.long")
    mask = response_mask.to(dtype=torch.bool)
    zeros = torch.zeros(batch, time, device=logits.device, dtype=torch.float32)
    if not bool(mask.any().item()):
        return zeros + logits.float().reshape(-1).sum() * 0
    selected_ids = target_ids[mask]
    if torch.any((selected_ids < 0) | (selected_ids >= vocab)):
        raise ValueError("target_ids are outside the vocab dimension on a response token")
    selected = logits[mask]
    if not torch.isfinite(selected).all():
        raise ValueError("response logits must be finite")
    log_probs = torch.log_softmax(selected.float(), dim=-1)
    gathered = log_probs.gather(1, selected_ids.unsqueeze(1)).squeeze(1)
    zeros[mask] = gathered
    return zeros


def schulman_k3_kl(
    policy_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Masked mean of exp(r) - r - 1, with r = log ref - log policy.

    The estimator is >= 0 for every finite clamped r. Samples are treated as
    draws from the policy, so the mean estimates KL(policy || ref). An empty
    mask returns 0.
    """

    policy, ref, mask = _aligned_pair(policy_logprobs, ref_logprobs, response_mask)
    token_kl = _k3_tokens(policy, ref)
    return _masked_mean(token_kl, mask)


def clipped_grpo_loss(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
) -> GRPOLossOutput:
    """Minimize the clipped surrogate plus ``kl_coef`` times Schulman k3.

    Token objective, averaged over the response mask:

        ratio = exp(log policy - log old)
        surrogate = min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)
        loss = mean(-surrogate + kl_coef * k3)

    ``advantages`` may be [batch, time] or [batch]. A group whose masked
    advantages are all 0 has loss 0, including the KL term, so a tied group
    does not move the weights. ``clip_fraction`` is the masked share of tokens
    whose ratio falls strictly outside [1-eps, 1+eps].
    """

    if not 0.0 < clip_eps < 1.0:
        raise ValueError("clip_eps must be inside (0, 1)")
    if kl_coef < 0:
        raise ValueError("kl_coef must be >= 0")
    policy, old, mask = _aligned_pair(policy_logprobs, old_logprobs, response_mask)
    ref = ref_logprobs if isinstance(ref_logprobs, torch.Tensor) else torch.as_tensor(ref_logprobs)
    if ref.shape != policy.shape:
        raise ValueError("ref_logprobs must match policy_logprobs")
    if not torch.isfinite(ref).all():
        raise ValueError("ref_logprobs must be finite")
    ref = ref.float()
    advantages = _broadcast_advantages(advantages, policy)
    if not torch.isfinite(advantages).all():
        raise ValueError("advantages must be finite")

    log_ratio = (policy - old).clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP)
    ratio = torch.exp(log_ratio)
    clipped_ratio = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    surrogate = torch.min(ratio * advantages, clipped_ratio * advantages)
    token_kl = _k3_tokens(policy, ref)
    per_token = -surrogate + kl_coef * token_kl
    outside = (ratio < (1.0 - clip_eps)) | (ratio > (1.0 + clip_eps))
    clip_fraction = _masked_mean(outside.float(), mask)
    mean_kl = _masked_mean(token_kl, mask)
    masked_advantage = advantages.abs() * mask
    zero_group = bool(mask.sum().item() == 0 or masked_advantage.sum().item() == 0)
    if zero_group:
        loss = policy.sum() * 0
    else:
        loss = _masked_mean(per_token, mask)
    return GRPOLossOutput(loss=loss, clip_fraction=clip_fraction, mean_kl=mean_kl)


def _k3_tokens(policy_logprobs: torch.Tensor, ref_logprobs: torch.Tensor) -> torch.Tensor:
    log_ratio = (ref_logprobs - policy_logprobs).clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP)
    return torch.exp(log_ratio) - log_ratio - 1


def _aligned_pair(
    policy_logprobs: torch.Tensor,
    other_logprobs: torch.Tensor,
    response_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if policy_logprobs.ndim != 2 or policy_logprobs.shape != other_logprobs.shape:
        raise ValueError("policy and paired log-probs must share shape [batch, time]")
    batch, time = policy_logprobs.shape
    _same_time_shape("response_mask", response_mask, batch, time)
    if not torch.isfinite(policy_logprobs).all() or not torch.isfinite(other_logprobs).all():
        raise ValueError("log-probs must be finite")
    mask = response_mask.to(dtype=policy_logprobs.dtype).float()
    if torch.any(mask < 0) or torch.any(mask > 1):
        raise ValueError("response_mask values must lie in [0, 1]")
    return policy_logprobs.float(), other_logprobs.float(), mask


def _broadcast_advantages(advantages: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    if not isinstance(advantages, torch.Tensor):
        advantages = torch.as_tensor(advantages, device=like.device)
    if advantages.ndim == 0:
        return advantages.float().expand_as(like)
    if advantages.shape == like.shape:
        return advantages.float()
    if advantages.ndim == 1 and advantages.shape[0] == like.shape[0]:
        return advantages.float().unsqueeze(1).expand_as(like)
    if advantages.shape == (like.shape[0], 1):
        return advantages.float().expand_as(like)
    raise ValueError("advantages must be [batch, time], [batch], or a scalar")


def _same_time_shape(name: str, tensor: torch.Tensor, batch: int, time: int) -> None:
    if tensor.shape != (batch, time):
        raise ValueError(f"{name} must have shape [batch, time]")


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum()
    if float(denom.item()) == 0.0:
        return values.sum() * 0
    return (values * mask).sum() / denom
