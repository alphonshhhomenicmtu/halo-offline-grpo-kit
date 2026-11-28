"""YAML schema for the two starter configs."""

from __future__ import annotations

from pathlib import Path

import pytest

from halo_grpo.config_schema import (
    ConfigSchemaError,
    attention_for_device,
    load_config,
    validate_config,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def test_shipped_configs_match_the_attention_selector():
    single = load_config(CONFIGS / "qwen3_4b_single_gpu_grpo.yaml")
    rocm = load_config(CONFIGS / "qwen3_8b_rocm_sdpa.yaml")
    assert single["model_name_or_path"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert single["attn_implementation"] == attention_for_device("rtx_pro_6000")
    assert single["attn_implementation"] == "flash_attention_2"
    assert single["num_generations"] == 8
    assert single["use_peft"] is True
    assert single["kl_coef"] == pytest.approx(0.04)
    assert single["environment_id"] == "your_environment_id"
    assert single["rewards"][0]["view"] == "full"
    assert rocm["model_name_or_path"] == "Qwen/Qwen3-8B"
    assert rocm["attn_implementation"] == attention_for_device("rocm") == "sdpa"
    assert rocm["rewards"][1]["checklist"] == ["checklist_item_placeholder"]
    assert "api_key" not in single and "api_key" not in rocm


def test_schema_rejects_secrets_wrong_attention_and_group_size():
    single = load_config(CONFIGS / "qwen3_4b_single_gpu_grpo.yaml")
    leaked = dict(single)
    leaked["api_key"] = "test-key"
    with pytest.raises(ConfigSchemaError):
        validate_config(leaked)

    rocm = dict(load_config(CONFIGS / "qwen3_8b_rocm_sdpa.yaml"))
    rocm["attn_implementation"] = "flash_attention_2"
    with pytest.raises(ConfigSchemaError, match="sdpa"):
        validate_config(rocm)

    bad_device = dict(single)
    bad_device["device_class"] = "b200"
    with pytest.raises(ConfigSchemaError, match="device_class"):
        validate_config(bad_device)

    bad_group = dict(single)
    bad_group["num_generations"] = 4
    with pytest.raises(ConfigSchemaError, match="8"):
        validate_config(bad_group)

    with pytest.raises(ConfigSchemaError):
        attention_for_device("b300")


def test_config_files_have_no_secret_shaped_tokens():
    for path in CONFIGS.glob("*.yaml"):
        raw = path.read_text(encoding="utf-8").lower()
        for snippet in ("api_key:", "hf_token", "bearer ", "akia", "sk-", "wc-"):
            assert snippet not in raw
