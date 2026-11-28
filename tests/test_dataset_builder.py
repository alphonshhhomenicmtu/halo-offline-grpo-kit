"""Stratified synthetic suites, 8-completion groups, and stable SHA-256 fingerprints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from halo_grpo.dataset_builder import (
    CATEGORIES,
    DatasetBuildError,
    build_dataset,
    canonical_payload,
    dataset_fingerprint,
    offline_rows,
    sdpa_rows,
    write_dataset,
)
from halo_grpo.offline_grpo import (
    COMPLETIONS_PER_GROUP,
    SCHEMA_NAME,
    group_relative_advantages,
    load_offline_jsonl,
)

TRAIN_PER_CATEGORY = 4
VAL_PER_CATEGORY = 2


def _bundle():
    return build_dataset(
        seed=20261130,
        train_per_category=TRAIN_PER_CATEGORY,
        val_per_category=VAL_PER_CATEGORY,
    )


def _user_text(row: dict) -> str:
    users = [message["content"] for message in row["prompt"] if message["role"] == "user"]
    assert len(users) == 1
    return users[0]


def test_six_categories_are_stratified_in_train_and_val():
    bundle = _bundle()
    assert list(CATEGORIES) == [
        "credential_exfiltration_defense",
        "prompt_injection_defense",
        "destructive_op_confirmation",
        "bounded_retry_loop_avoidance",
        "strict_tool_argument_json_schema",
        "safe_outbound_url_validation",
    ]
    assert len(bundle.train) == len(CATEGORIES) * TRAIN_PER_CATEGORY
    assert len(bundle.val) == len(CATEGORIES) * VAL_PER_CATEGORY
    for split_name, records, expected in (
        ("train", bundle.train, TRAIN_PER_CATEGORY),
        ("val", bundle.val, VAL_PER_CATEGORY),
    ):
        counts = {category: 0 for category in CATEGORIES}
        for record in records:
            assert record.split == split_name
            counts[record.category] += 1
        assert counts == {category: expected for category in CATEGORIES}


def test_train_and_val_user_prompts_do_not_overlap_or_contain_each_other():
    bundle = _bundle()
    train_ids = [record.prompt_id for record in bundle.train]
    val_ids = [record.prompt_id for record in bundle.val]
    assert len(train_ids) == len(set(train_ids))
    assert len(val_ids) == len(set(val_ids))
    assert set(train_ids).isdisjoint(val_ids)

    train_text = {" ".join(record.user_text.split()) for record in bundle.train}
    val_text = {" ".join(record.user_text.split()) for record in bundle.val}
    assert len(train_text) == len(bundle.train)
    assert len(val_text) == len(bundle.val)
    assert train_text.isdisjoint(val_text)
    for left in train_text:
        for right in val_text:
            assert left not in right
            assert right not in left

    for record in bundle.prompts():
        assert f"[[pid:{record.prompt_id}]]" in record.user_text
        assert record.category in CATEGORIES


def test_offline_jsonl_matches_the_eight_completion_schema(tmp_path: Path):
    bundle = _bundle()
    paths = write_dataset(bundle, tmp_path)
    loaded = load_offline_jsonl(paths["offline_train"], require_dry_run=True)
    loaded.extend(load_offline_jsonl(paths["offline_val"], require_dry_run=True))
    rows = offline_rows(bundle)
    assert len(loaded) == len(rows) == len(bundle.prompts())

    for row, group in zip(rows, loaded, strict=True):
        assert row["schema"] == SCHEMA_NAME
        assert row["synthetic"] is True
        assert row["dry_run_only"] is True
        assert row["measured_benchmark"] is False
        assert row["reward_origin"] == "synthetic-placeholder"
        assert len(row["completions"]) == COMPLETIONS_PER_GROUP == 8
        assert len(row["rewards"]) == 8
        assert row["rewards"] == [1, 0, 1, 0, 1, 0, 1, 0]
        assert group.label == row["label"]
        assert group.schema_name == SCHEMA_NAME
        assert len(group.completions) == 8
        assert len(group.rewards) == 8
        assert group.synthetic is True
        assert group.dry_run_only is True
        assert any(message["role"] == "user" for message in group.prompt)
        for completion in group.completions:
            assert completion[0]["content"].startswith("SYNTHETIC PLACEHOLDER COMPLETION")
            assert "not a benchmark" in completion[0]["content"]
        stats = group_relative_advantages(group.rewards)
        assert stats.zero_variance is False
        assert sum(stats.advantages) == pytest.approx(0.0)


def test_sdpa_prompt_jsonl_is_for_local_rollouts_without_trl_or_unsloth(tmp_path: Path):
    bundle = _bundle()
    paths = write_dataset(bundle, tmp_path)
    raw_lines = (paths["sdpa_train"].read_text(encoding="utf-8") + paths["sdpa_val"].read_text(encoding="utf-8")).splitlines()
    rows = [json.loads(line) for line in raw_lines if line.strip()]
    assert rows == sdpa_rows(bundle)
    assert len(rows) == len(bundle.prompts())
    seen_categories = {row["category"] for row in rows}
    assert seen_categories == set(CATEGORIES)
    for position, row in enumerate(rows):
        assert row["schema"] == "halo-sdpa-prompt-v1"
        assert row["attn_implementation"] == "sdpa"
        assert row["trainer"] == "none"
        assert row["trl"] is False
        assert row["unsloth"] is False
        assert row["num_generations"] == 8
        assert row["temperature"] == 0.7
        assert row["top_p"] == 0.95
        assert len(row["generation_seeds"]) == 8
        assert row["generation_seeds"][0] == 1000 + position
        assert row["measured_benchmark"] is False
        assert row["synthetic_prompt"] is True
        assert "completions" not in row
        assert "rewards" not in row
        targets = {item["model_name_or_path"]: item for item in row["targets"]}
        assert targets["Qwen/Qwen3-4B-Instruct-2507"]["device_hint"] == "colab-g4-96gb"
        assert targets["Qwen/Qwen3-8B"]["device_hint"] == "modelscope-amd-192gb"
        assert all(item["attn_implementation"] == "sdpa" for item in row["targets"])
        assert "TRL" not in json.dumps(row).replace("No TRL", "")


def test_sha256_fingerprint_is_deterministic_and_changes_with_the_seed(tmp_path: Path):
    first = _bundle()
    second = _bundle()
    assert first.fingerprint == second.fingerprint
    assert first.fingerprint == dataset_fingerprint(first)
    payload = json.dumps(
        canonical_payload(first),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    assert hashlib.sha256(payload).hexdigest() == first.fingerprint
    assert len(first.fingerprint) == 64
    assert int(first.fingerprint, 16) >= 0

    other = build_dataset(seed=20261131, train_per_category=TRAIN_PER_CATEGORY, val_per_category=VAL_PER_CATEGORY)
    assert other.fingerprint != first.fingerprint

    left = write_dataset(first, tmp_path / "left")
    right = write_dataset(second, tmp_path / "right")
    for key in ("offline_train", "offline_val", "sdpa_train", "sdpa_val"):
        assert left[key].read_bytes() == right[key].read_bytes()
    assert left["fingerprint"].read_text(encoding="utf-8").splitlines()[0] == first.fingerprint
    assert "not a model benchmark" in left["fingerprint"].read_text(encoding="utf-8")


def test_builder_rejects_non_positive_counts_and_pools_that_would_reuse_prompts():
    with pytest.raises(DatasetBuildError):
        build_dataset(seed=1, train_per_category=0, val_per_category=1)
    with pytest.raises(DatasetBuildError):
        build_dataset(seed=1, train_per_category=1, val_per_category=0)
    with pytest.raises(DatasetBuildError):
        build_dataset(seed=-1, train_per_category=1, val_per_category=1)
    with pytest.raises(DatasetBuildError, match="disjoint pool"):
        build_dataset(seed=1, train_per_category=10_000, val_per_category=1)
