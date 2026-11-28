"""Group-mean advantages and the 8-completion JSONL contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from halo_grpo.offline_grpo import (
    TrajectorySchemaError,
    group_relative_advantages,
    load_offline_jsonl,
    parse_group,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples" / "synthetic_trajectories.jsonl"


def test_alternating_tied_and_kl_penalty():
    alternating = group_relative_advantages([1, 0, 1, 0, 1, 0, 1, 0])
    assert alternating.zero_variance is False
    assert alternating.advantages == (0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5)
    assert sum(alternating.advantages) == pytest.approx(0.0)

    tied = group_relative_advantages([0.5] * 8)
    assert tied.zero_variance is True
    assert tied.advantages == (0.0,) * 8

    split = group_relative_advantages([1, 1, 1, 1, 0, 0, 0, 0])
    assert split.advantages == (0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5)

    kl_only = group_relative_advantages([1] * 8, kl=[0, 1, 0, 1, 0, 1, 0, 1], kl_coef=0.04)
    assert kl_only.zero_variance is False
    assert kl_only.advantages[0] == pytest.approx(0.02)
    assert kl_only.advantages[1] == pytest.approx(-0.02)
    assert sum(kl_only.advantages) == pytest.approx(0.0)

    still_tied = group_relative_advantages([1] * 8, kl=[0.2] * 8, kl_coef=0.04)
    assert still_tied.zero_variance is True
    assert still_tied.advantages == (0.0,) * 8


def test_rejects_bad_groups():
    with pytest.raises(TrajectorySchemaError):
        group_relative_advantages([1, 0, 1])
    with pytest.raises(ValueError):
        group_relative_advantages([1] * 8, kl_coef=-0.1)
    with pytest.raises(ValueError):
        group_relative_advantages([1] * 8, kl=[-1, 0, 0, 0, 0, 0, 0, 0])


def test_fixture_has_five_synthetic_groups():
    groups = load_offline_jsonl(FIXTURE, require_dry_run=True)
    assert len(groups) == 5
    assert [group.label for group in groups] == [
        "synthetic-alternating-group",
        "synthetic-tied-group",
        "synthetic-split-group",
        "synthetic-tool-call-group",
        "synthetic-kl-only-group",
    ]
    for group in groups:
        assert group.synthetic is True
        assert group.dry_run_only is True
        assert len(group.completions) == 8
        assert len(group.rewards) == 8
        assert group.prompt[0]["content"].startswith("SYNTHETIC DRY-RUN FIXTURE")
    tool_group = groups[3]
    assert tool_group.completions[0][0]["tool_calls"][0]["function"]["name"] == "store_note"


def test_loader_rejects_short_groups_and_unmarked_rows(tmp_path: Path):
    base = json.loads(FIXTURE.read_text(encoding="utf-8").splitlines()[0])
    short = dict(base)
    short["completions"] = short["completions"][:7]
    short["rewards"] = short["rewards"][:7]
    with pytest.raises(TrajectorySchemaError, match="8"):
        parse_group(short)

    unmarked = dict(base)
    unmarked["synthetic"] = False
    unmarked["dry_run_only"] = False
    parsed = parse_group(unmarked)
    assert parsed.synthetic is False
    with pytest.raises(TrajectorySchemaError, match="dry-run"):
        parse_group(unmarked, require_dry_run=True)

    path = tmp_path / "bad.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(TrajectorySchemaError, match="invalid JSON"):
        load_offline_jsonl(path)
