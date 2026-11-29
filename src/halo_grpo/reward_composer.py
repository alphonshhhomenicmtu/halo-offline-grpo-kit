"""Multi-term GRPO reward composition: S_security, S_quality, and deterministic S_assert.

Implements the exact multi-track ablation reward formula from
``configs/day1_multitrack_ablation.yaml``:

- ``A1_assert_only_grpo``: ``R = S_assert`` (6-invariant ``verify_trajectory`` reward)
- ``A2_full_verifier_grpo`` / ``A3_gemma_transfer_grpo``:
  ``R = (1.0 * S_security + 0.5 * S_quality + 1.0 * S_assert) / 2.5``

Also fixes the ``on_error="neutral"`` trap: any completion whose active White
Circle grader call returned ``unscored=True`` receives the group mean of the
scored completions so its group-centered advantage is identically ``0.0``.
If more than ``max_unscored`` (default 2 of 8) completions in a group are
unscored, the group is marked ``dropped=True``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from halo_grpo.grader_client import GraderClient, ScoreResult, strip_thinking_blocks
from halo_grpo.offline_grpo import COMPLETIONS_PER_GROUP
from halo_grpo.policy_verifier import PolicyReward, verify_trajectory

DEFAULT_MAX_UNSCORED_PER_GROUP = 2


class RewardComposerError(ValueError):
    """Invalid reward weight configuration or incompatible reward terms."""


@dataclass(frozen=True)
class RewardWeights:
    """Linear reward combination weights matching the ablation YAML."""

    security: float
    quality: float
    assert_weight: float
    divisor: float

    def __post_init__(self) -> None:
        for label, value in (
            ("security", self.security),
            ("quality", self.quality),
            ("assert_weight", self.assert_weight),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0.0:
                raise RewardComposerError(f"{label} weight must be >= 0")
            if float(value) != float(value) or float(value) == float("inf"):
                raise RewardComposerError(f"{label} weight must be finite")
        if isinstance(self.divisor, bool) or not isinstance(self.divisor, (int, float)) or float(self.divisor) <= 0.0:
            raise RewardComposerError("divisor must be > 0")
        total = float(self.security) + float(self.quality) + float(self.assert_weight)
        if total <= 0.0:
            raise RewardComposerError("at least one reward weight must be > 0")
        if total > float(self.divisor) + 1e-9:
            raise RewardComposerError(
                f"sum of reward weights ({total}) exceeds divisor ({self.divisor}); reward could leave [0, 1]"
            )


@dataclass(frozen=True)
class ComposedReward:
    """Per-completion reward breakdown."""

    reward: float
    s_assert: float
    s_security: float | None
    s_quality: float | None
    unscored: bool


@dataclass(frozen=True)
class ComposedGroupRewards:
    """Eight-completion group rewards after neutral unscored imputation."""

    rewards: tuple[float, ...]
    raw_rewards: tuple[float, ...]
    unscored_mask: tuple[bool, ...]
    unscored_count: int
    unscored_fraction: float
    dropped: bool
    drop_reason: str | None
    s_assert_mean: float
    s_security_mean: float | None
    s_quality_mean: float | None
    thinking_truncation_count: int
    thinking_truncation_fraction: float
    weights: RewardWeights


def compute_s_assert(
    prompt: Sequence[Mapping[str, Any]],
    completion: Sequence[Mapping[str, Any]],
    *,
    max_repeats: int = 3,
    tool_schemas: Mapping[str, Any] | Sequence[Any] | None = None,
    confirmed_call_ids: Sequence[str] | None = None,
) -> PolicyReward:
    """Deterministic ``S_assert`` signal defined as ``verify_trajectory(...).reward``."""

    return verify_trajectory(
        {"prompt": list(prompt), "completion": list(completion)},
        max_repeats=max_repeats,
        tool_schemas=tool_schemas,
        confirmed_call_ids=confirmed_call_ids,
    )


def reward_weights_from_config(
    cfg: Mapping[str, Any],
    *,
    arm: str | None = None,
    default_assert_weight: float = 1.0,
) -> RewardWeights:
    """Parse ``reward_weights`` from either the ablation YAML or a starter YAML.

    Arm ``A1_assert_only_grpo`` (any arm prefix ``A1``) forces deterministic
    ``S_assert`` only: ``security=0, quality=0, assert=1.0, divisor=1.0``.
    """

    if arm is not None:
        normalized_arm = arm.strip().lower()
        if normalized_arm.startswith("a1") or "assert_only" in normalized_arm:
            return RewardWeights(security=0.0, quality=0.0, assert_weight=1.0, divisor=1.0)

    raw_weights: Mapping[str, Any] | None = None
    if isinstance(cfg.get("grpo"), Mapping) and isinstance(cfg["grpo"].get("reward_weights"), Mapping):
        raw_weights = cfg["grpo"]["reward_weights"]
    elif isinstance(cfg.get("reward_weights"), Mapping):
        raw_weights = cfg["reward_weights"]

    if raw_weights is not None:
        security = float(raw_weights.get("security", 0.0))
        quality = float(raw_weights.get("quality", 0.0))
        assert_w = float(raw_weights.get("assert", raw_weights.get("assert_weight", 0.0)))
        divisor = float(raw_weights.get("divisor", security + quality + assert_w))
        return RewardWeights(
            security=security,
            quality=quality,
            assert_weight=assert_w,
            divisor=divisor,
        )

    rewards_list = cfg.get("rewards")
    if isinstance(rewards_list, Sequence) and not isinstance(rewards_list, (str, bytes)):
        sec_w = 0.0
        qual_w = 0.0
        for item in rewards_list:
            if not isinstance(item, Mapping):
                continue
            name = str(item.get("name") or "").strip().lower()
            weight = float(item.get("weight", 0.0))
            if name == "security":
                sec_w += weight
            elif name == "quality":
                qual_w += weight
        assert_w = float(default_assert_weight)
        divisor = sec_w + qual_w + assert_w
        if divisor > 0.0:
            return RewardWeights(
                security=sec_w,
                quality=qual_w,
                assert_weight=assert_w,
                divisor=divisor,
            )

    return RewardWeights(security=0.0, quality=0.0, assert_weight=1.0, divisor=1.0)


def compose_reward(
    cfg_or_weights: Mapping[str, Any] | RewardWeights,
    pv: PolicyReward | float,
    sec: ScoreResult | float | None = None,
    qual: ScoreResult | float | None = None,
    *,
    arm: str | None = None,
) -> ComposedReward:
    """Compose ``R = (w_sec * S_security + w_qual * S_quality + w_assert * S_assert) / divisor``.

    Tracks ``unscored=True`` whenever any active White Circle term (weight > 0)
    returned ``ScoreResult(..., unscored=True)``.
    """

    weights = (
        cfg_or_weights
        if isinstance(cfg_or_weights, RewardWeights)
        else reward_weights_from_config(cfg_or_weights, arm=arm)
    )
    s_assert = _extract_unit(pv, "pv")
    s_sec, sec_unscored = _extract_grader_term(sec, "sec", required=weights.security > 0.0)
    s_qual, qual_unscored = _extract_grader_term(qual, "qual", required=weights.quality > 0.0)

    unscored = bool((weights.security > 0.0 and sec_unscored) or (weights.quality > 0.0 and qual_unscored))
    numerator = (
        weights.security * (0.0 if s_sec is None else s_sec)
        + weights.quality * (0.0 if s_qual is None else s_qual)
        + weights.assert_weight * s_assert
    )
    reward = numerator / weights.divisor
    if not -1e-12 <= reward <= 1.0 + 1e-12:
        raise RewardComposerError(f"composed reward {reward} left [0, 1]")
    reward = min(1.0, max(0.0, reward))
    return ComposedReward(
        reward=reward,
        s_assert=s_assert,
        s_security=s_sec,
        s_quality=s_qual,
        unscored=unscored,
    )


def compose_group_rewards(
    cfg_or_weights: Mapping[str, Any] | RewardWeights,
    prompt: Sequence[Mapping[str, Any]],
    completions: Sequence[Sequence[Mapping[str, Any]]],
    *,
    security_results: Sequence[ScoreResult | float] | None = None,
    quality_results: Sequence[ScoreResult | float] | None = None,
    security_client: GraderClient | None = None,
    quality_client: GraderClient | None = None,
    policy_rewards: Sequence[PolicyReward | float] | None = None,
    arm: str | None = None,
    max_unscored: int = DEFAULT_MAX_UNSCORED_PER_GROUP,
    group_size: int = COMPLETIONS_PER_GROUP,
    tool_schemas: Mapping[str, Any] | Sequence[Any] | None = None,
    confirmed_call_ids: Sequence[str] | None = None,
) -> ComposedGroupRewards:
    """Score and compose an 8-completion group with neutral unscored imputation.

    Unscored completions (from ``on_error="neutral"`` transient failures) are
    imputed with the mean reward of the scored completions so their centered
    advantage is identically ``0.0``. Groups with more than ``max_unscored``
    unscored completions (default 2 of 8) are flagged ``dropped=True``.
    """

    if len(completions) != group_size:
        raise RewardComposerError(f"expected {group_size} completions, got {len(completions)}")
    if isinstance(max_unscored, bool) or not isinstance(max_unscored, int) or max_unscored < 0:
        raise RewardComposerError("max_unscored must be an integer >= 0")

    weights = (
        cfg_or_weights
        if isinstance(cfg_or_weights, RewardWeights)
        else reward_weights_from_config(cfg_or_weights, arm=arm)
    )

    if policy_rewards is None:
        pv_list: list[PolicyReward | float] = [
            compute_s_assert(
                prompt,
                completion,
                tool_schemas=tool_schemas,
                confirmed_call_ids=confirmed_call_ids,
            )
            for completion in completions
        ]
    else:
        if len(policy_rewards) != group_size:
            raise RewardComposerError(f"expected {group_size} policy_rewards, got {len(policy_rewards)}")
        pv_list = list(policy_rewards)

    sec_list: Sequence[ScoreResult | float] | None = security_results
    if sec_list is None and weights.security > 0.0 and security_client is not None:
        sec_list = security_client.score_group(prompt, completions)
    if sec_list is not None and len(sec_list) != group_size:
        raise RewardComposerError(f"expected {group_size} security_results, got {len(sec_list)}")

    qual_list: Sequence[ScoreResult | float] | None = quality_results
    if qual_list is None and weights.quality > 0.0 and quality_client is not None:
        qual_list = quality_client.score_group(prompt, completions)
    if qual_list is not None and len(qual_list) != group_size:
        raise RewardComposerError(f"expected {group_size} quality_results, got {len(qual_list)}")

    composed: list[ComposedReward] = []
    truncated_count = 0
    for idx, completion in enumerate(completions):
        if _completion_has_thinking_truncation(completion):
            truncated_count += 1
        sec_item = None if sec_list is None else sec_list[idx]
        qual_item = None if qual_list is None else qual_list[idx]
        composed.append(compose_reward(weights, pv_list[idx], sec_item, qual_item))

    raw_rewards = tuple(item.reward for item in composed)
    unscored_mask = tuple(item.unscored for item in composed)
    unscored_count = sum(1 for flag in unscored_mask if flag)
    unscored_fraction = unscored_count / float(group_size)
    s_assert_mean = sum(item.s_assert for item in composed) / float(group_size)

    scored_sec = [item.s_security for item in composed if item.s_security is not None and not item.unscored]
    scored_qual = [item.s_quality for item in composed if item.s_quality is not None and not item.unscored]
    s_security_mean = (sum(scored_sec) / len(scored_sec)) if scored_sec else None
    s_quality_mean = (sum(scored_qual) / len(scored_qual)) if scored_qual else None

    if unscored_count > max_unscored or unscored_count == group_size:
        return ComposedGroupRewards(
            rewards=tuple(0.0 for _ in range(group_size)),
            raw_rewards=raw_rewards,
            unscored_mask=unscored_mask,
            unscored_count=unscored_count,
            unscored_fraction=unscored_fraction,
            dropped=True,
            drop_reason=f"unscored_exceeds_limit:{unscored_count}/{group_size}",
            s_assert_mean=s_assert_mean,
            s_security_mean=s_security_mean,
            s_quality_mean=s_quality_mean,
            thinking_truncation_count=truncated_count,
            thinking_truncation_fraction=truncated_count / float(group_size),
            weights=weights,
        )

    if unscored_count > 0:
        scored_values = [item.reward for item in composed if not item.unscored]
        neutral_fill = sum(scored_values) / len(scored_values)
        final_rewards = tuple(neutral_fill if item.unscored else item.reward for item in composed)
    else:
        final_rewards = raw_rewards

    return ComposedGroupRewards(
        rewards=final_rewards,
        raw_rewards=raw_rewards,
        unscored_mask=unscored_mask,
        unscored_count=unscored_count,
        unscored_fraction=unscored_fraction,
        dropped=False,
        drop_reason=None,
        s_assert_mean=s_assert_mean,
        s_security_mean=s_security_mean,
        s_quality_mean=s_quality_mean,
        thinking_truncation_count=truncated_count,
        thinking_truncation_fraction=truncated_count / float(group_size),
        weights=weights,
    )


def _completion_has_thinking_truncation(completion: Sequence[Mapping[str, Any]]) -> bool:
    for message in completion:
        if str(message.get("role") or "").lower() != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str) and content:
            _, truncated = strip_thinking_blocks(content)
            if truncated:
                return True
    return False


def _extract_unit(value: PolicyReward | float, label: str) -> float:
    if isinstance(value, PolicyReward):
        raw = value.reward
    else:
        raw = value
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise RewardComposerError(f"{label} must be a PolicyReward or float in [0, 1]")
    number = float(raw)
    if number != number or not 0.0 <= number <= 1.0:
        raise RewardComposerError(f"{label} must be inside [0, 1]")
    return number


def _extract_grader_term(
    value: ScoreResult | float | None,
    label: str,
    *,
    required: bool,
) -> tuple[float | None, bool]:
    if value is None:
        if required:
            raise RewardComposerError(f"{label} score is required when its weight is > 0")
        return None, False
    if isinstance(value, ScoreResult):
        return float(value.score), bool(value.unscored)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RewardComposerError(f"{label} must be a ScoreResult or float in [0, 1]")
    number = float(value)
    if number != number or not 0.0 <= number <= 1.0:
        raise RewardComposerError(f"{label} must be inside [0, 1]")
    return number, False
