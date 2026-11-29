"""Build a Hugging Face model card from a real config and a real eval summary.

The card copies hyperparameters and any caller-supplied aggregates. It does not
invent benchmark scores, and it does not print API keys.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from halo_grpo.config_schema import SECRET_KEYS, ConfigSchemaError, validate_config
from halo_grpo.grader_client import API_VERSION, CHECKLIST_FLAG_CONFIDENCE, MAX_EVENTS_PER_REQUEST
from halo_grpo.offline_grpo import COMPLETIONS_PER_GROUP

EVAL_SCHEMA = "halo-eval-summary-v1"
LIVE_PROVENANCE = "live-grader"
OFFLINE_PROVENANCE = "offline-dry-run"
MOCK_PROVENANCE = "mock-grader"
PROVENANCE_VALUES = {LIVE_PROVENANCE, OFFLINE_PROVENANCE, MOCK_PROVENANCE}
LIVE_ENDPOINTS = {
    "https://us.whitecircle.com/api/events",
    "https://eu.whitecircle.com/api/events",
}
PLACEHOLDER_ENVIRONMENT = "your_environment_id"
_GIT_SHA = re.compile(r"^[0-9a-f]{7,40}$")
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$")
_ENV_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,79}$")
_REJECTED_RUN_IDS = {"mock", "dry-run", "placeholder", "test", "offline", "synthetic"}
_HYPERPARAM_KEYS = (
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
    "method",
    "device_class",
    "dry_run_banner",
)


class ModelCardError(ValueError):
    """The inputs cannot be turned into an honest model card."""


class LiveProvenanceError(ModelCardError):
    """A live-grader badge was requested without a real non-mock run record."""


@dataclass(frozen=True)
class HardwareMetadata:
    """Machine facts supplied by the caller. Nothing here is measured by this module."""

    gpu_name: str
    gpu_count: int
    device_class: str
    vram_gb: float | None = None
    driver: str | None = None
    torch_version: str | None = None


@dataclass(frozen=True)
class ModelCardBuilder:
    """Render one model card. Construction validates. ``render`` is deterministic."""

    config: Mapping[str, Any]
    evaluation: Mapping[str, Any]
    git_sha: str
    hardware: HardwareMetadata
    config_label: str
    evaluation_label: str

    def __post_init__(self) -> None:
        if not isinstance(self.config, Mapping) or not isinstance(self.evaluation, Mapping):
            raise ModelCardError("config and evaluation must be mappings")
        _reject_secret_keys(self.config, "config")
        _reject_secret_keys(self.evaluation, "evaluation")
        try:
            validate_config(dict(self.config))
        except ConfigSchemaError as exc:
            raise ModelCardError(str(exc)) from exc
        _validate_hardware(self.hardware, str(self.config["device_class"]))
        _validate_git_sha(self.git_sha)
        _validate_evaluation(self.evaluation)
        if not self.config_label.strip() or not self.evaluation_label.strip():
            raise ModelCardError("config_label and evaluation_label are required")

    @classmethod
    def from_files(
        cls,
        config_path: str | Path,
        evaluation_path: str | Path,
        git_sha: str,
        hardware: HardwareMetadata,
    ) -> ModelCardBuilder:
        config_file = Path(config_path)
        evaluation_file = Path(evaluation_path)
        config = _load_yaml_mapping(config_file)
        evaluation = _load_json_mapping(evaluation_file)
        return cls(
            config=config,
            evaluation=evaluation,
            git_sha=git_sha,
            hardware=hardware,
            config_label=config_file.as_posix(),
            evaluation_label=evaluation_file.as_posix(),
        )

    def render(self) -> str:
        provenance = str(self.evaluation["provenance"])
        front = _frontmatter(self.config, provenance, self.git_sha)
        body = "\n".join(
            [
                _title(self.config),
                "",
                _provenance_section(self),
                "",
                _hyperparam_section(self.config),
                "",
                _reward_section(self.config),
                "",
                _command_section(self.config, provenance),
                "",
                _hardware_section(self.hardware),
                "",
                _evaluation_section(self.evaluation),
                "",
            ]
        )
        return front + body


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    _reject_secret_text(raw, path.name)
    data = yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise ModelCardError(f"{path.name} root must be a mapping")
    return data


def _load_json_mapping(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    _reject_secret_text(raw, path.name)
    try:
        data = json.loads(raw, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ModelCardError(f"{path.name} is not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ModelCardError(f"{path.name} root must be a JSON object")
    return data


def _reject_json_constant(name: str) -> None:
    raise ModelCardError(f"invalid JSON number {name}")


def _validate_git_sha(git_sha: str) -> None:
    if _GIT_SHA.fullmatch(git_sha) is None:
        raise ModelCardError("git_sha must be 7 to 40 lowercase hex characters")


def _validate_hardware(hardware: HardwareMetadata, config_device: str) -> None:
    if not isinstance(hardware.gpu_name, str) or not hardware.gpu_name.strip():
        raise ModelCardError("hardware.gpu_name is required")
    if isinstance(hardware.gpu_count, bool) or not isinstance(hardware.gpu_count, int) or hardware.gpu_count < 1:
        raise ModelCardError("hardware.gpu_count must be a positive integer")
    if hardware.device_class.strip().lower() != config_device.strip().lower():
        raise ModelCardError(
            f"hardware.device_class {hardware.device_class!r} does not match config {config_device!r}"
        )
    if hardware.vram_gb is not None and (
        isinstance(hardware.vram_gb, bool)
        or not isinstance(hardware.vram_gb, (int, float))
        or float(hardware.vram_gb) <= 0
    ):
        raise ModelCardError("hardware.vram_gb must be above 0 when set")
    for label, value in (("driver", hardware.driver), ("torch_version", hardware.torch_version)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ModelCardError(f"hardware.{label} must be a non-empty string when set")


def _validate_evaluation(evaluation: Mapping[str, Any]) -> None:
    if evaluation.get("schema") != EVAL_SCHEMA:
        raise ModelCardError(f"evaluation.schema must be {EVAL_SCHEMA}")
    provenance = evaluation.get("provenance")
    if provenance not in PROVENANCE_VALUES:
        raise ModelCardError("evaluation.provenance must be offline-dry-run, mock-grader, or live-grader")
    mock = _require_bool(evaluation, "mock")
    synthetic = _require_bool(evaluation, "synthetic")
    dry_run_only = _require_bool(evaluation, "dry_run_only")
    requests = evaluation.get("network_requests")
    if isinstance(requests, bool) or not isinstance(requests, int) or requests < 0:
        raise ModelCardError("evaluation.network_requests must be an integer >= 0")
    _optional_count(evaluation, "groups_scored")
    _optional_count(evaluation, "completions_scored")
    _validate_reported_metrics(evaluation.get("reported_metrics", None))
    if provenance == MOCK_PROVENANCE:
        if not mock or requests != 0:
            raise ModelCardError("mock-grader summaries must set mock true and network_requests 0")
        return
    if provenance == OFFLINE_PROVENANCE:
        if mock or requests != 0 or not dry_run_only:
            raise ModelCardError(
                "offline-dry-run summaries must set mock false, dry_run_only true, and network_requests 0"
            )
        return
    _require_live(evaluation, mock, synthetic, dry_run_only, requests)


def _require_live(
    evaluation: Mapping[str, Any],
    mock: bool,
    synthetic: bool,
    dry_run_only: bool,
    requests: int,
) -> None:
    """Raise unless every live-run fact is present. A mock or dry file cannot wear the badge."""

    problems: list[str] = []
    if mock:
        problems.append("mock is true")
    if synthetic:
        problems.append("synthetic is true")
    if dry_run_only:
        problems.append("dry_run_only is true")
    if requests < 1:
        problems.append("network_requests is 0")
    endpoint = evaluation.get("endpoint")
    if endpoint not in LIVE_ENDPOINTS:
        problems.append("endpoint is not the White Circle /api/events URL")
    if evaluation.get("api_version") != API_VERSION:
        problems.append(f"api_version is not {API_VERSION}")
    run_id = evaluation.get("run_id")
    if not isinstance(run_id, str) or _RUN_ID.fullmatch(run_id) is None or run_id.lower() in _REJECTED_RUN_IDS:
        problems.append("run_id is missing or placeholder")
    environment = evaluation.get("environment_id")
    if (
        not isinstance(environment, str)
        or environment == PLACEHOLDER_ENVIRONMENT
        or _ENV_ID.fullmatch(environment) is None
    ):
        problems.append("environment_id is missing or still the placeholder")
    if problems:
        raise LiveProvenanceError(
            "refusing live-grader badge without a real non-mock run: " + "; ".join(problems)
        )


def _optional_count(evaluation: Mapping[str, Any], name: str) -> None:
    if name not in evaluation or evaluation[name] is None:
        return
    value = evaluation[name]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelCardError(f"evaluation.{name} must be an integer >= 0")


def _validate_reported_metrics(metrics: object) -> None:
    if metrics is None:
        return
    if not isinstance(metrics, Mapping):
        raise ModelCardError("evaluation.reported_metrics must be an object when present")
    for key, value in metrics.items():
        if not isinstance(key, str) or not key.strip() or key.lower() in SECRET_KEYS:
            raise ModelCardError("reported metric names must be plain strings")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ModelCardError(f"reported metric {key!r} must be a finite number copied from the summary")
        if value != value or value in (float("inf"), float("-inf")):
            raise ModelCardError(f"reported metric {key!r} must be finite")


def _require_bool(data: Mapping[str, Any], name: str) -> bool:
    value = data.get(name)
    if not isinstance(value, bool):
        raise ModelCardError(f"evaluation.{name} must be a boolean")
    return value


def _reject_secret_keys(value: object, where: str) -> None:
    if isinstance(value, Mapping):
        hits = sorted(str(key).lower() for key in value if str(key).lower() in SECRET_KEYS)
        if hits:
            raise ModelCardError(f"{where} contains secret-shaped keys: {hits}")
        for key, item in value.items():
            _reject_secret_keys(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_secret_keys(item, f"{where}[{index}]")


def _reject_secret_text(raw: str, name: str) -> None:
    lowered = raw.lower()
    for needle in ("api_key:", "whitecircle_api_key", "hf_token", "authorization:", "bearer "):
        if needle in lowered:
            raise ModelCardError(f"{name} contains secret-shaped text")


def _frontmatter(config: Mapping[str, Any], provenance: str, git_sha: str) -> str:
    tags = ["grpo", "lora", "offline-grpo", "peft", "text-generation", "whitecircle"]
    lines = [
        "---",
        "license: mit",
        f"base_model: {_yaml_string(str(config['model_name_or_path']))}",
        "library_name: peft",
        "pipeline_tag: text-generation",
        "language:",
        "- en",
        "tags:",
        *[f"- {tag}" for tag in tags],
        f"halo_grader_provenance: {_yaml_string(provenance)}",
        f"halo_git_sha: {_yaml_string(git_sha)}",
        "---",
        "",
    ]
    return "\n".join(lines)


def _yaml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)


def _title(config: Mapping[str, Any]) -> str:
    model = str(config["model_name_or_path"])
    return f"# {model} offline GRPO LoRA"


def _provenance_section(builder: ModelCardBuilder) -> str:
    evaluation = builder.evaluation
    lines = [
        "## Provenance",
        "",
        f"- config file: `{builder.config_label}`",
        f"- evaluation file: `{builder.evaluation_label}`",
        f"- git sha: `{builder.git_sha}`",
        f"- config dry_run_banner: `{_fmt(builder.config['dry_run_banner'])}`",
        f"- grader provenance: `{evaluation['provenance']}`",
        f"- mock: `{_fmt(evaluation['mock'])}`",
        f"- synthetic: `{_fmt(evaluation['synthetic'])}`",
        f"- dry_run_only: `{_fmt(evaluation['dry_run_only'])}`",
        f"- network_requests: `{evaluation['network_requests']}`",
    ]
    if evaluation["provenance"] != LIVE_PROVENANCE:
        lines.append("- live-grader badge: withheld")
        lines.append(
            "- This file records an offline or mock summary. A live badge requires a non-mock "
            f"`{API_VERSION}` POST to White Circle `/api/events` with a real run id."
        )
    else:
        lines.append("- live-grader badge: emitted")
        lines.append(f"- endpoint: `{evaluation['endpoint']}`")
        lines.append(f"- api_version: `{evaluation['api_version']}`")
        lines.append(f"- run_id: `{evaluation['run_id']}`")
        lines.append(f"- environment_id: `{evaluation['environment_id']}`")
    return "\n".join(lines)


def _hyperparam_section(config: Mapping[str, Any]) -> str:
    payload = {key: config[key] for key in _HYPERPARAM_KEYS}
    dumped = yaml.safe_dump(payload, sort_keys=False, allow_unicode=False).rstrip()
    return "\n".join(
        [
            "## LoRA and GRPO hyperparameters",
            "",
            "Copied from the config file. These are starter settings, not a measured training result.",
            "",
            "```yaml",
            dumped,
            "```",
        ]
    )


def _reward_section(config: Mapping[str, Any]) -> str:
    reward_dump = yaml.safe_dump(list(config["rewards"]), sort_keys=False, allow_unicode=False).rstrip()
    return "\n".join(
        [
            "## White Circle trajectory reward",
            "",
            "Each reward term is scored with `GraderClient` against the published events API.",
            "",
            f"- `POST https://<region>.whitecircle.com/api/events` with header `whitecircle-version: {API_VERSION}`.",
            f"- Events are batched at {MAX_EVENTS_PER_REQUEST} under one `external_session_id` per completion.",
            "- `view: final` sends the prompt plus the last assistant turn. `view: full` sends every completion turn. `digest` is refused.",
            "- Assistant text and tool-call arguments at or after the prompt are policy events. Tool outputs are uploaded and do not lower the score.",
            "- Prompt turns do not lower the score. An empty assistant completion scores 0.",
            "- A policy list scores `1 - (flagged policies / listed policies)`. A checklist uses that same fraction.",
            f"- Checklist rows are flagged when `1 - score` is at least {CHECKLIST_FLAG_CONFIDENCE}.",
            "- The term that enters the group is `weight * score ** exponent`. Score stays inside [0, 1].",
            f"- Offline GRPO groups are exactly {COMPLETIONS_PER_GROUP} completions.",
            "- `adjusted = reward - kl_coef * kl` using the config `kl_coef`. Advantage is the group mean of `adjusted`.",
            "- Training runs pass `kl=None` at advantage time because `clipped_grpo_loss` already applies `kl_coef * k3` directly in the token loss (no KL double-counting).",
            "- When `old_logprobs` are not re-tokenized from the sampler, importance ratio stays 1.0 (REINFORCE with group baseline + Schulman k3 KL).",
            "- A zero-spread group forces every advantage to 0. This starter does not use Halo's quantile normalization.",
            "- `kl_coef` in the config is a starter constant, not a measured KL.",
            "",
            "Reward terms from the config:",
            "",
            "```yaml",
            reward_dump,
            "```",
        ]
    )


def _command_section(config: Mapping[str, Any], provenance: str) -> str:
    device = str(config["device_class"]).strip().lower()
    backend = "rocm" if device in {"rocm", "amd"} else "cuda"
    command = f"scripts/run_grpo_launcher.sh --mode offline-score --backend {backend}"
    if provenance == LIVE_PROVENANCE:
        command += " --live-grader"
    lines = [
        "## Reproducible command",
        "",
        "```bash",
        command,
        "```",
        "",
        "`--mode offline-score` runs `scripts/dry_run_pipeline.py`. It does not POST `/api/events` and it does not print a training score.",
        f"The launcher selects the YAML for `--backend {backend}` from the repo `configs/` directory. Hyperparameters above were read from `{config.get('model_name_or_path')}`.",
    ]
    if provenance == LIVE_PROVENANCE:
        lines.append(
            "`--live-grader` only checks that `WHITE_CIRCLE_API_KEY` is set. The value is never printed and is not written into this card."
        )
    else:
        lines.append("Do not add `--live-grader` for this summary. The evaluation file is not a live grader run.")
    return "\n".join(lines)


def _hardware_section(hardware: HardwareMetadata) -> str:
    lines = [
        "## Hardware metadata",
        "",
        f"- gpu_name: `{hardware.gpu_name}`",
        f"- gpu_count: `{hardware.gpu_count}`",
        f"- device_class: `{hardware.device_class}`",
    ]
    if hardware.vram_gb is not None:
        lines.append(f"- vram_gb: `{_fmt(hardware.vram_gb)}`")
    if hardware.driver is not None:
        lines.append(f"- driver: `{hardware.driver}`")
    if hardware.torch_version is not None:
        lines.append(f"- torch_version: `{hardware.torch_version}`")
    lines.append("- These fields are caller-supplied. This builder does not probe the machine.")
    return "\n".join(lines)


def _evaluation_section(evaluation: Mapping[str, Any]) -> str:
    lines = [
        "## Evaluation summary",
        "",
        f"- schema: `{evaluation['schema']}`",
    ]
    for name in ("groups_scored", "completions_scored"):
        if name in evaluation and evaluation[name] is not None:
            lines.append(f"- {name}: `{evaluation[name]}`")
    metrics = evaluation.get("reported_metrics")
    if not isinstance(metrics, Mapping) or len(metrics) == 0:
        lines.append("- No benchmark scores are recorded in the evaluation summary.")
        lines.append("- This builder does not fill in missing scores.")
        return "\n".join(lines)
    lines.append("- Aggregates below are copied from `reported_metrics` in the evaluation JSON.")
    lines.append("- This builder does not measure them and does not add any other score.")
    for key in sorted(metrics):
        lines.append(f"- {key}: `{_fmt(metrics[key])}`")
    return "\n".join(lines)


def _fmt(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return format(value, ".12g")
    return str(value)
