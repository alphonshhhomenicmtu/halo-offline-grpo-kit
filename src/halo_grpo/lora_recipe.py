"""Pure-PyTorch LoRA adapters for the Halo offline GRPO starter.

``LoRALinear`` wraps one frozen ``nn.Linear``. Matrix B starts at exact zeros,
so the initial delta is exact zero. Matrix A is Kaiming uniform or Gaussian,
drawn from a private ``torch.Generator`` so the global RNG is left alone.
The same math runs on CPU, CUDA, and ROCm because the forward uses only
``F.linear`` on the parameter device. Nothing here reads the environment.

``export_lora_adapter`` writes a PEFT-style ``adapter_config.json``, a
LoRA-only ``adapter_model.bin``, and a SHA-256 manifest of those two files.
``load_lora_adapter`` checks the manifest and copies the tensors back.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

HALO_CAUSAL_LM_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
ADAPTER_CONFIG_NAME = "adapter_config.json"
ADAPTER_WEIGHTS_NAME = "adapter_model.bin"
ADAPTER_MANIFEST_NAME = "adapter_manifest.json"
MANIFEST_SCHEMA = "halo-lora-adapter-manifest-v1"
_WEIGHT_PREFIX = "base_model.model."
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
        re.DOTALL,
    ),
    re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"ghp_[A-Za-z0-9]{8,}"),
    re.compile(r"xox[a-z]-[A-Za-z0-9\-]{8,}", re.IGNORECASE),
)


class LoraRecipeError(ValueError):
    """The LoRA recipe could not inject, export, or reload an adapter."""


@dataclass(frozen=True)
class LoraInjection:
    """Trainable counts cover A and B only. Total counts every parameter."""

    trainable_params: int
    total_params: int
    modules: tuple[str, ...]


class LoRALinear(nn.Module):
    """Frozen linear plus a rank-r update: ``x @ A^T @ B^T * (alpha / r)``."""

    def __init__(
        self,
        base: nn.Linear,
        r: int,
        alpha: float,
        *,
        seed: int,
        init: str = "kaiming",
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise LoraRecipeError("LoRALinear wraps an nn.Linear")
        if isinstance(r, bool) or not isinstance(r, int) or r < 1:
            raise LoraRecipeError("r must be an integer >= 1")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or float(alpha) < 0:
            raise LoraRecipeError("alpha must be >= 0")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise LoraRecipeError("seed must be an integer >= 0")
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = r
        self.lora_alpha = float(alpha)
        self.scaling = self.lora_alpha / float(r)
        self.init = init
        self.weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        if base.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(base.bias.detach().clone(), requires_grad=False)
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, dtype=self.weight.dtype, device=self.weight.device))
        self.lora_B = nn.Parameter(
            torch.empty(self.out_features, r, dtype=self.weight.dtype, device=self.weight.device)
        )
        self.reset_lora_parameters(seed, init)

    def reset_lora_parameters(self, seed: int, init: str = "kaiming") -> None:
        """Draw A from a private generator and set B to exact zeros."""

        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise LoraRecipeError("seed must be an integer >= 0")
        buffer = torch.empty(self.r, self.in_features, dtype=self.weight.dtype)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        if init == "kaiming":
            nn.init.kaiming_uniform_(buffer, a=math.sqrt(5), generator=generator)
        elif init == "gaussian":
            std = 1.0 / math.sqrt(self.in_features)
            nn.init.normal_(buffer, mean=0.0, std=std, generator=generator)
        else:
            raise LoraRecipeError("init must be 'kaiming' or 'gaussian'")
        with torch.no_grad():
            self.lora_A.copy_(buffer.to(dtype=self.lora_A.dtype, device=self.lora_A.device))
            self.lora_B.zero_()
        self.lora_A.requires_grad_(True)
        self.lora_B.requires_grad_(True)
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base = F.linear(inputs, self.weight, self.bias)
        delta = F.linear(F.linear(inputs, self.lora_A), self.lora_B) * self.scaling
        return base + delta


def inject_lora_adapters(
    model: nn.Module,
    target_modules: Sequence[str],
    r: int,
    alpha: float,
    *,
    seed: int = 0,
    init: str = "kaiming",
) -> LoraInjection:
    """Replace matching linears. Non-LoRA parameters are frozen."""

    if not isinstance(model, nn.Module):
        raise LoraRecipeError("model must be an nn.Module")
    targets = _target_set(target_modules)
    if any(isinstance(module, LoRALinear) for module in model.modules()):
        raise LoraRecipeError("model already has LoRA adapters")
    matches = [
        name
        for name, module in model.named_modules()
        if name and isinstance(module, nn.Linear) and (name in targets or name.rsplit(".", 1)[-1] in targets)
    ]
    if not matches:
        raise LoraRecipeError("no Linear modules matched target_modules")
    matched_leaves = {name.rsplit(".", 1)[-1] for name in matches}
    matched_full = set(matches)
    missing = sorted(target for target in targets if target not in matched_leaves and target not in matched_full)
    if missing:
        raise LoraRecipeError(f"target_modules not found: {missing}")
    for index, name in enumerate(sorted(matches)):
        base = _lookup(model, name)
        if not isinstance(base, nn.Linear):
            raise LoraRecipeError(f"{name} is not an nn.Linear")
        _replace(model, name, LoRALinear(base, r, alpha, seed=seed + index, init=init))
    _freeze_non_lora(model)
    return _report(model)


def export_lora_adapter(
    model: nn.Module,
    out_dir: str | Path,
    base_model_name: str,
    r: int,
    alpha: float,
    target_modules: Sequence[str],
) -> Path:
    """Write PEFT config, LoRA tensors only, and a SHA-256 manifest."""

    if not isinstance(base_model_name, str) or not base_model_name.strip():
        raise LoraRecipeError("base_model_name must be a non-empty string")
    if _contains_secret(base_model_name):
        raise LoraRecipeError("base_model_name contains secret-shaped text")
    modules = _lora_modules(model)
    if not modules:
        raise LoraRecipeError("model has no LoRA adapters to export")
    targets = _target_set(target_modules)
    leaves = {name.rsplit(".", 1)[-1] for name in modules}
    if leaves != targets and set(modules) != targets:
        raise LoraRecipeError("target_modules do not match the injected adapters")
    ranks = {module.r for module in modules.values()}
    alphas = {module.lora_alpha for module in modules.values()}
    if ranks != {int(r)} or alphas != {float(alpha)}:
        raise LoraRecipeError("export r and alpha must match the injected adapters")
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    config = _adapter_config(base_model_name, int(r), float(alpha), tuple(sorted(leaves)))
    config_path = directory / ADAPTER_CONFIG_NAME
    weights_path = directory / ADAPTER_WEIGHTS_NAME
    config_path.write_text(_canonical_json(config), encoding="utf-8")
    tensors = {
        f"{_WEIGHT_PREFIX}{name}.lora_A.weight": module.lora_A.detach().to("cpu").contiguous()
        for name, module in sorted(modules.items())
    }
    tensors.update(
        {
            f"{_WEIGHT_PREFIX}{name}.lora_B.weight": module.lora_B.detach().to("cpu").contiguous()
            for name, module in sorted(modules.items())
        }
    )
    torch.save(tensors, weights_path)
    manifest = {
        "files": [
            {"name": ADAPTER_CONFIG_NAME, "sha256": sha256_file(config_path)},
            {"name": ADAPTER_WEIGHTS_NAME, "sha256": sha256_file(weights_path)},
        ],
        "schema": MANIFEST_SCHEMA,
    }
    (directory / ADAPTER_MANIFEST_NAME).write_text(_canonical_json(manifest), encoding="utf-8")
    return directory


def load_lora_adapter(
    model: nn.Module,
    out_dir: str | Path,
    *,
    seed: int = 0,
    init: str = "kaiming",
) -> LoraInjection:
    """Verify the manifest, inject if needed, and copy A and B exactly."""

    directory = Path(out_dir)
    manifest = _read_json(directory / ADAPTER_MANIFEST_NAME)
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise LoraRecipeError("adapter manifest schema is not recognized")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise LoraRecipeError("adapter manifest has no files")
    for entry in files:
        if not isinstance(entry, dict):
            raise LoraRecipeError("adapter manifest entry must be an object")
        name = entry.get("name")
        digest = entry.get("sha256")
        if not isinstance(name, str) or not isinstance(digest, str):
            raise LoraRecipeError("adapter manifest entry needs name and sha256")
        path = directory / name
        if not path.is_file():
            raise LoraRecipeError(f"adapter file is missing: {name}")
        actual = sha256_file(path)
        if actual != digest:
            raise LoraRecipeError(f"sha256 mismatch for {name}")
    config = _read_json(directory / ADAPTER_CONFIG_NAME)
    if config.get("peft_type") != "LORA":
        raise LoraRecipeError("adapter_config peft_type must be LORA")
    rank = config.get("r")
    alpha = config.get("lora_alpha")
    targets = config.get("target_modules")
    if isinstance(rank, bool) or not isinstance(rank, int):
        raise LoraRecipeError("adapter_config r must be an integer")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise LoraRecipeError("adapter_config lora_alpha must be a number")
    if not isinstance(targets, list) or not all(isinstance(item, str) for item in targets):
        raise LoraRecipeError("adapter_config target_modules must be a list of strings")
    if not any(isinstance(module, LoRALinear) for module in model.modules()):
        inject_lora_adapters(model, targets, rank, float(alpha), seed=seed, init=init)
    modules = _lora_modules(model)
    payload = torch.load(directory / ADAPTER_WEIGHTS_NAME, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not payload:
        raise LoraRecipeError("adapter weights must be a non-empty dict")
    expected = {
        f"{_WEIGHT_PREFIX}{name}.lora_A.weight" for name in modules
    } | {
        f"{_WEIGHT_PREFIX}{name}.lora_B.weight" for name in modules
    }
    if set(payload) != expected:
        raise LoraRecipeError("adapter weights do not match the injected LoRA parameters")
    with torch.no_grad():
        for name, module in modules.items():
            a_key = f"{_WEIGHT_PREFIX}{name}.lora_A.weight"
            b_key = f"{_WEIGHT_PREFIX}{name}.lora_B.weight"
            a_tensor = payload[a_key]
            b_tensor = payload[b_key]
            if not isinstance(a_tensor, torch.Tensor) or not isinstance(b_tensor, torch.Tensor):
                raise LoraRecipeError("adapter weights must be tensors")
            if tuple(a_tensor.shape) != tuple(module.lora_A.shape) or tuple(b_tensor.shape) != tuple(module.lora_B.shape):
                raise LoraRecipeError(f"adapter shape mismatch for {name}")
            module.lora_A.copy_(a_tensor.to(dtype=module.lora_A.dtype, device=module.lora_A.device))
            module.lora_B.copy_(b_tensor.to(dtype=module.lora_B.dtype, device=module.lora_B.device))
    _freeze_non_lora(model)
    return _report(model)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _adapter_config(base_model_name: str, r: int, alpha: float, target_modules: tuple[str, ...]) -> dict[str, Any]:
    return {
        "base_model_name_or_path": base_model_name,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": r,
        "target_modules": list(target_modules),
        "task_type": "CAUSAL_LM",
        "use_rslora": False,
    }


def _lora_modules(model: nn.Module) -> dict[str, LoRALinear]:
    return {name: module for name, module in model.named_modules() if isinstance(module, LoRALinear)}


def _report(model: nn.Module) -> LoraInjection:
    trainable = 0
    total = 0
    for _name, param in model.named_parameters():
        count = param.numel()
        total += count
        if param.requires_grad:
            trainable += count
    modules = tuple(sorted(_lora_modules(model)))
    return LoraInjection(trainable_params=trainable, total_params=total, modules=modules)


def _freeze_non_lora(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        param.requires_grad_(name.endswith("lora_A") or name.endswith("lora_B"))


def _target_set(target_modules: Sequence[str]) -> set[str]:
    if isinstance(target_modules, str) or not isinstance(target_modules, Sequence) or not target_modules:
        raise LoraRecipeError("target_modules must be a non-empty sequence of names")
    names = set(target_modules)
    if not all(isinstance(name, str) and name.strip() for name in names):
        raise LoraRecipeError("target_modules must be non-empty strings")
    return names


def _lookup(model: nn.Module, qualified: str) -> nn.Module:
    current: nn.Module = model
    for part in qualified.split("."):
        current = getattr(current, part)
    return current


def _replace(model: nn.Module, qualified: str, module: nn.Module) -> None:
    parts = qualified.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LoraRecipeError(f"could not read {path.name}") from exc
    if not isinstance(payload, dict):
        raise LoraRecipeError(f"{path.name} must be an object")
    return payload


def _contains_secret(value: str) -> bool:
    return any(pattern.search(value) for pattern in _SECRET_PATTERNS)


def iter_lora_parameters(model: nn.Module) -> Iterable[tuple[str, nn.Parameter]]:
    """Yield trainable A and B parameters in name order."""

    for name, param in model.named_parameters():
        if name.endswith("lora_A") or name.endswith("lora_B"):
            yield name, param
