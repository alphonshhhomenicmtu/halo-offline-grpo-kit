"""Validate the starter YAML files. They describe a run. They do not record one."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ALLOWED_KEYS = {
    "schema_version",
    "method",
    "dry_run_banner",
    "device_class",
    "model_name_or_path",
    "attn_implementation",
    "use_peft",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "lora_target_modules",
    "num_generations",
    "kl_coef",
    "learning_rate",
    "lr_scheduler_type",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "max_prompt_length",
    "max_completion_length",
    "max_steps",
    "save_strategy",
    "logging_steps",
    "dataset",
    "environment_id",
    "rewards",
    "runtime_note",
}
SECRET_KEYS = {
    "api_key",
    "whitecircle_api_key",
    "hf_token",
    "wandb_api_key",
    "aws_secret_access_key",
    "aws_access_key_id",
    "authorization",
    "token",
    "secret",
}
ATTENTION = {"sdpa", "flash_attention_2"}
ROCM_DEVICES = {"rocm", "amd"}
CC12_DEVICES = {"rtx_pro_6000", "blackwell_cc_12", "rtx_50"}
PLACEHOLDER_ENVIRONMENT = "your_environment_id"


class ConfigSchemaError(ValueError):
    """The YAML is not a starter config this kit can vouch for."""


def attention_for_device(device_class: str) -> str:
    """Pick the attention backend this kit is willing to name.

    Compute capability 12.x (RTX PRO 6000 and RTX 50-series) does not run the
    FA4 kernel the Blackwell server image auto-selects, so the starter asks for
    ``flash_attention_2``. ROCm gets ``sdpa``. B200 and B300 stay on the Halo
    image and are intentionally not given a default here.
    """

    key = device_class.strip().lower()
    if key in ROCM_DEVICES:
        return "sdpa"
    if key in CC12_DEVICES:
        return "flash_attention_2"
    raise ConfigSchemaError(
        f"no attention default for {device_class!r}; this kit only selects sdpa or flash_attention_2"
    )


def load_config(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    raw = file_path.read_text(encoding="utf-8")
    _reject_secret_text(raw, file_path.name)
    data = yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise ConfigSchemaError("config root must be a mapping")
    return validate_config(data)


def validate_config(data: dict[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(data) - ALLOWED_KEYS)
    if unknown:
        raise ConfigSchemaError(f"unknown keys: {unknown}")
    secret_hits = sorted(set(data) & SECRET_KEYS)
    if secret_hits:
        raise ConfigSchemaError(f"secret-shaped keys are not allowed: {secret_hits}")
    if data.get("schema_version") != 1:
        raise ConfigSchemaError("schema_version must be 1")
    if data.get("method") != "offline_grpo":
        raise ConfigSchemaError("method must be offline_grpo")
    if data.get("dry_run_banner") is not True:
        raise ConfigSchemaError("dry_run_banner must be true on starter configs")
    device = data.get("device_class")
    if not isinstance(device, str) or not device.strip():
        raise ConfigSchemaError("device_class is required")
    attn = data.get("attn_implementation")
    if attn not in ATTENTION:
        raise ConfigSchemaError("attn_implementation must be sdpa or flash_attention_2")
    device_key = device.strip().lower()
    if device_key in ROCM_DEVICES:
        if attn != "sdpa":
            raise ConfigSchemaError("ROCm configs must set attn_implementation to sdpa")
    elif device_key in CC12_DEVICES:
        pass
    else:
        raise ConfigSchemaError(
            "device_class must be rtx_pro_6000, blackwell_cc_12, rtx_50, rocm, or amd"
        )
    model = data.get("model_name_or_path")
    if not isinstance(model, str) or "/" not in model:
        raise ConfigSchemaError("model_name_or_path must be a Hub id")
    if data.get("use_peft") is not True:
        raise ConfigSchemaError("use_peft must be true")
    _positive_int(data, "lora_r")
    _positive_int(data, "lora_alpha")
    dropout = data.get("lora_dropout")
    if not isinstance(dropout, (int, float)) or isinstance(dropout, bool) or not 0.0 <= float(dropout) < 1.0:
        raise ConfigSchemaError("lora_dropout must be inside [0, 1)")
    modules = data.get("lora_target_modules")
    if not isinstance(modules, list) or not modules or not all(isinstance(item, str) and item for item in modules):
        raise ConfigSchemaError("lora_target_modules must be a non-empty list of names")
    if data.get("num_generations") != 8:
        raise ConfigSchemaError("num_generations must be 8")
    _non_negative_number(data, "kl_coef")
    _positive_number(data, "learning_rate")
    if data.get("lr_scheduler_type") != "constant":
        raise ConfigSchemaError("lr_scheduler_type must be constant for this starter")
    _positive_int(data, "per_device_train_batch_size")
    _positive_int(data, "gradient_accumulation_steps")
    _positive_int(data, "max_prompt_length")
    _positive_int(data, "max_completion_length")
    _positive_int(data, "max_steps")
    if data.get("save_strategy") != "no":
        raise ConfigSchemaError("starter configs keep save_strategy no until a real run is intentional")
    _positive_int(data, "logging_steps")
    dataset = data.get("dataset")
    if not isinstance(dataset, str) or not dataset.endswith(".jsonl"):
        raise ConfigSchemaError("dataset must be a jsonl path")
    if data.get("environment_id") != PLACEHOLDER_ENVIRONMENT:
        raise ConfigSchemaError("environment_id must stay the placeholder your_environment_id")
    _validate_rewards(data.get("rewards"))
    note = data.get("runtime_note")
    if note is not None and not isinstance(note, str):
        raise ConfigSchemaError("runtime_note must be a string")
    return data


def _validate_rewards(rewards: object) -> None:
    if not isinstance(rewards, list) or not rewards:
        raise ConfigSchemaError("rewards must be a non-empty list")
    for index, term in enumerate(rewards):
        if not isinstance(term, dict):
            raise ConfigSchemaError(f"rewards[{index}] must be a mapping")
        extra = set(term) & SECRET_KEYS
        if extra:
            raise ConfigSchemaError(f"rewards[{index}] contains secret-shaped keys")
        if term.get("source") != "whitecircle":
            raise ConfigSchemaError(f"rewards[{index}].source must be whitecircle")
        if not isinstance(term.get("name"), str) or not term["name"]:
            raise ConfigSchemaError(f"rewards[{index}].name is required")
        weight = term.get("weight")
        if not isinstance(weight, (int, float)) or isinstance(weight, bool):
            raise ConfigSchemaError(f"rewards[{index}].weight must be a number")
        exponent = term.get("exponent", 1)
        if isinstance(exponent, bool) or not isinstance(exponent, (int, float)) or float(exponent) <= 0:
            raise ConfigSchemaError(f"rewards[{index}].exponent must be above 0")
        if term.get("view") not in ("final", "full"):
            raise ConfigSchemaError(f"rewards[{index}].view must be final or full")
        if term.get("region") not in ("us", "eu"):
            raise ConfigSchemaError(f"rewards[{index}].region must be us or eu")
        if term.get("environment_id") != PLACEHOLDER_ENVIRONMENT:
            raise ConfigSchemaError(f"rewards[{index}].environment_id must be the placeholder")
        policies = term.get("policies")
        checklist = term.get("checklist")
        if policies and checklist:
            raise ConfigSchemaError(f"rewards[{index}] lists policies and a checklist")
        if policies is None and checklist is None:
            raise ConfigSchemaError(f"rewards[{index}] needs policies or a checklist")
        for field_name in ("policies", "checklist"):
            value = term.get(field_name)
            if value is None:
                continue
            if not isinstance(value, list) or not value or not all(isinstance(item, str) and item for item in value):
                raise ConfigSchemaError(f"rewards[{index}].{field_name} must be a list of ids")


def _positive_int(data: dict[str, Any], name: str) -> None:
    value = data.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigSchemaError(f"{name} must be a positive integer")


def _positive_number(data: dict[str, Any], name: str) -> None:
    value = data.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0:
        raise ConfigSchemaError(f"{name} must be above 0")


def _non_negative_number(data: dict[str, Any], name: str) -> None:
    value = data.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0:
        raise ConfigSchemaError(f"{name} must be >= 0")


def _reject_secret_text(raw: str, name: str) -> None:
    lowered = raw.lower()
    banned_snippets = ("api_key:", "hf_token", "bearer ", "akia", "sk-", "wc-")
    for snippet in banned_snippets:
        if snippet in lowered:
            raise ConfigSchemaError(f"{name} contains a secret-shaped token ({snippet.strip()})")
