"""Offline GRPO groups: 8 completions, one shared prompt, group-mean advantages.

Upstream Halo's offline trainer defaults to quantile normalization. This starter
uses the group-mean baseline the single-GPU recipe needs:

    adjusted_i = reward_i - kl_coef * kl_i
    advantage_i = 0                      when every adjusted value is equal
    advantage_i = adjusted_i - mean      otherwise

A tied group has no learning signal, so the guard forces zeros instead of a
divide-by-zero or a fake spread. Rewards in the file are caller-supplied. This
module does not measure them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

COMPLETIONS_PER_GROUP = 8
SCHEMA_NAME = "halo-offline-grpo-v1"
_ADVANTAGE_TOLERANCE = 1e-12


class TrajectorySchemaError(ValueError):
    """A JSONL row is not an 8-completion offline group."""


@dataclass(frozen=True)
class GroupAdvantages:
    rewards: tuple[float, ...]
    kl: tuple[float, ...]
    kl_coef: float
    adjusted_rewards: tuple[float, ...]
    advantages: tuple[float, ...]
    zero_variance: bool

    @property
    def effective_advantage_scale(self) -> float:
        """Mean absolute advantage across the group (diagnostic for step size)."""

        if not self.advantages:
            return 0.0
        return sum(abs(value) for value in self.advantages) / len(self.advantages)


@dataclass(frozen=True)
class OfflineGroup:
    label: str
    prompt: tuple[dict[str, object], ...]
    completions: tuple[tuple[dict[str, object], ...], ...]
    rewards: tuple[float, ...]
    kl: tuple[float, ...] | None
    synthetic: bool
    dry_run_only: bool
    schema_name: str


def group_relative_advantages(
    rewards: Sequence[float],
    kl: Sequence[float] | None = None,
    kl_coef: float = 0.0,
    *,
    group_size: int = COMPLETIONS_PER_GROUP,
    normalize_std: bool = False,
    std_eps: float = 1e-4,
    loss_handles_kl: bool = False,
) -> GroupAdvantages:
    """Center one group, with optional std normalization and KL double-count guard.

    When ``loss_handles_kl`` is true (the standard setup with ``clipped_grpo_loss``
    applying ``kl_coef * k3`` directly in the token loss), passing both non-None
    ``kl`` and ``kl_coef > 0`` raises ``ValueError`` so KL is never double-counted.
    """

    if group_size < 2:
        raise ValueError("group_size must be at least 2")
    if len(rewards) != group_size:
        raise TrajectorySchemaError(f"expected {group_size} rewards, got {len(rewards)}")
    if kl_coef < 0:
        raise ValueError("kl_coef must be >= 0")
    if std_eps <= 0:
        raise ValueError("std_eps must be > 0")
    if loss_handles_kl and kl is not None and kl_coef > 0.0:
        raise ValueError(
            "KL would be double-counted: pass kl=None (or kl_coef=0.0) when the GRPO loss already applies kl_coef * k3"
        )
    reward_values = tuple(_finite_float(value, "reward") for value in rewards)
    if kl is None:
        kl_values = tuple(0.0 for _ in reward_values)
    else:
        if len(kl) != group_size:
            raise TrajectorySchemaError(f"expected {group_size} kl values, got {len(kl)}")
        kl_values = tuple(_finite_float(value, "kl") for value in kl)
        if any(value < 0 for value in kl_values):
            raise ValueError("kl values must be >= 0")
    adjusted = tuple(reward - kl_coef * penalty for reward, penalty in zip(reward_values, kl_values, strict=True))
    mean = sum(adjusted) / len(adjusted)
    zero_variance = all(abs(value - mean) <= _ADVANTAGE_TOLERANCE for value in adjusted)
    if zero_variance:
        advantages = tuple(0.0 for _ in adjusted)
    elif normalize_std:
        variance = sum((value - mean) ** 2 for value in adjusted) / len(adjusted)
        std = math.sqrt(variance)
        advantages = tuple((value - mean) / (std + std_eps) for value in adjusted)
    else:
        advantages = tuple(value - mean for value in adjusted)
    return GroupAdvantages(
        rewards=reward_values,
        kl=kl_values,
        kl_coef=kl_coef,
        adjusted_rewards=adjusted,
        advantages=advantages,
        zero_variance=zero_variance,
    )


def load_offline_jsonl(
    path: str | Path,
    *,
    group_size: int = COMPLETIONS_PER_GROUP,
    require_dry_run: bool = False,
) -> list[OfflineGroup]:
    """Load groups from JSONL. Blank lines are ignored. The file is not resumed."""

    file_path = Path(path)
    if not file_path.is_file():
        raise TrajectorySchemaError(f"trajectory file not found: {file_path}")
    groups: list[OfflineGroup] = []
    text = file_path.read_text(encoding="utf-8")
    for line_number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TrajectorySchemaError(f"line {line_number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise TrajectorySchemaError(f"line {line_number}: row must be an object")
        try:
            groups.append(parse_group(row, group_size=group_size, require_dry_run=require_dry_run))
        except TrajectorySchemaError as exc:
            raise TrajectorySchemaError(f"line {line_number}: {exc}") from exc
    if not groups:
        raise TrajectorySchemaError("trajectory file has no groups")
    return groups


def parse_group(
    row: Mapping[str, object],
    *,
    group_size: int = COMPLETIONS_PER_GROUP,
    require_dry_run: bool = False,
) -> OfflineGroup:
    schema_name = str(row.get("schema") or "")
    if schema_name != SCHEMA_NAME:
        raise TrajectorySchemaError(f"schema must be {SCHEMA_NAME!r}")
    label = row.get("label")
    if not isinstance(label, str) or not label.strip():
        raise TrajectorySchemaError("label must be a non-empty string")
    synthetic = _require_bool(row, "synthetic")
    dry_run_only = _require_bool(row, "dry_run_only")
    if require_dry_run and (not synthetic or not dry_run_only):
        raise TrajectorySchemaError("dry-run loader refuses rows that are not synthetic dry-run fixtures")
    prompt = _message_list(row.get("prompt"), "prompt")
    if not prompt or not any(message.get("role") == "user" for message in prompt):
        raise TrajectorySchemaError("prompt must include a user message")
    completions_raw = row.get("completions")
    if not isinstance(completions_raw, list) or len(completions_raw) != group_size:
        found = len(completions_raw) if isinstance(completions_raw, list) else "not-a-list"
        raise TrajectorySchemaError(f"completions must hold {group_size} message lists, got {found}")
    completions: list[tuple[dict[str, object], ...]] = []
    for index, completion in enumerate(completions_raw):
        messages = _message_list(completion, f"completions[{index}]")
        if not _has_assistant_signal(messages):
            raise TrajectorySchemaError(f"completions[{index}] has no assistant text or tool call")
        completions.append(tuple(messages))
    rewards = _number_list(row.get("rewards"), "rewards", group_size)
    kl_raw = row.get("kl")
    kl = None if kl_raw is None else _number_list(kl_raw, "kl", group_size, minimum=0.0)
    return OfflineGroup(
        label=label,
        prompt=tuple(prompt),
        completions=tuple(completions),
        rewards=rewards,
        kl=kl,
        synthetic=synthetic,
        dry_run_only=dry_run_only,
        schema_name=schema_name,
    )


def _require_bool(row: Mapping[str, object], name: str) -> bool:
    value = row.get(name)
    if not isinstance(value, bool):
        raise TrajectorySchemaError(f"{name} must be a boolean")
    return value


def _message_list(value: object, name: str) -> list[dict[str, object]]:
    if not isinstance(value, list):
        raise TrajectorySchemaError(f"{name} must be a list")
    messages: list[dict[str, object]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict) or not isinstance(item.get("role"), str):
            raise TrajectorySchemaError(f"{name}[{index}] must be an object with a role")
        messages.append(dict(item))
    return messages


def _has_assistant_signal(messages: Sequence[Mapping[str, object]]) -> bool:
    for message in messages:
        if message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return True
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            return True
    return False


def _number_list(value: object, name: str, size: int, minimum: float | None = None) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != size:
        found = len(value) if isinstance(value, list) else "not-a-list"
        raise TrajectorySchemaError(f"{name} must hold {size} numbers, got {found}")
    numbers = tuple(_finite_float(item, name) for item in value)
    if minimum is not None and any(item < minimum for item in numbers):
        raise TrajectorySchemaError(f"{name} values must be >= {minimum}")
    return numbers


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrajectorySchemaError(f"{name} must be a finite number")
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise TrajectorySchemaError(f"{name} must be a finite number")
    return number
