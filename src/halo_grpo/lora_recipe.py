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

import contextlib
import hashlib
import json
import math
import re
import struct
from collections.abc import Iterable, Iterator, Mapping, Sequence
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
ADAPTER_SAFETENSORS_NAME = "adapter_model.safetensors"
ADAPTER_MANIFEST_NAME = "adapter_manifest.json"
MANIFEST_SCHEMA = "halo-lora-adapter-manifest-v1"
_WEIGHT_PREFIX = "base_model.model."
_TORCH_TO_ST_DTYPE: dict[torch.dtype, str] = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}
_ST_TO_TORCH_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _TORCH_TO_ST_DTYPE.items()}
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
        self.adapter_enabled = True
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
        if not self.adapter_enabled or self.scaling == 0.0:
            return base
        delta = F.linear(F.linear(inputs, self.lora_A), self.lora_B) * self.scaling
        return base + delta


@contextlib.contextmanager
def disable_lora_adapters(model: nn.Module) -> Iterator[nn.Module]:
    """Temporarily disable all injected LoRA deltas so the frozen base acts as the reference model."""

    modules = _lora_modules(model)
    if not modules:
        raise LoraRecipeError("model has no LoRA adapters to disable")
    previous = {name: module.adapter_enabled for name, module in modules.items()}
    try:
        for module in modules.values():
            module.adapter_enabled = False
        yield model
    finally:
        for name, module in modules.items():
            module.adapter_enabled = previous[name]


def save_safetensors(
    tensors: Mapping[str, torch.Tensor],
    path: str | Path,
    *,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write a HuggingFace-compatible ``.safetensors`` file (uses ``safetensors.torch`` when installed)."""

    out_path = Path(path)
    ordered = {key: tensor.detach().to("cpu").contiguous() for key, tensor in sorted(tensors.items())}
    try:
        from safetensors.torch import save_file  # type: ignore[import-not-found]
    except ImportError:
        save_file = None
    meta = dict(metadata) if metadata is not None else {"format": "pt"}
    if save_file is not None:
        save_file(ordered, str(out_path), metadata=meta)
        return out_path

    header: dict[str, Any] = {}
    if meta:
        header["__metadata__"] = {str(k): str(v) for k, v in meta.items()}
    chunks: list[bytes] = []
    offset = 0
    for key, tensor in ordered.items():
        if tensor.dtype not in _TORCH_TO_ST_DTYPE:
            raise LoraRecipeError(f"unsupported safetensors dtype: {tensor.dtype}")
        raw = _tensor_to_raw_bytes(tensor)
        end = offset + len(raw)
        header[key] = {
            "dtype": _TORCH_TO_ST_DTYPE[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    with out_path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for chunk in chunks:
            handle.write(chunk)
    return out_path


def load_safetensors(path: str | Path) -> dict[str, torch.Tensor]:
    """Read tensors from a ``.safetensors`` file (uses ``safetensors.torch`` when installed)."""

    in_path = Path(path)
    try:
        from safetensors.torch import load_file  # type: ignore[import-not-found]
    except ImportError:
        load_file = None
    if load_file is not None:
        return dict(load_file(str(in_path), device="cpu"))

    raw = in_path.read_bytes()
    if len(raw) < 8:
        raise LoraRecipeError("safetensors file is truncated")
    (header_len,) = struct.unpack("<Q", raw[:8])
    if 8 + header_len > len(raw):
        raise LoraRecipeError("safetensors header exceeds file length")
    try:
        header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LoraRecipeError("invalid safetensors JSON header") from exc
    if not isinstance(header, dict):
        raise LoraRecipeError("safetensors header must be a JSON object")
    data_base = 8 + header_len
    tensors: dict[str, torch.Tensor] = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise LoraRecipeError(f"invalid safetensors entry for {key}")
        dtype_name = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if dtype_name not in _ST_TO_TORCH_DTYPE:
            raise LoraRecipeError(f"unsupported safetensors dtype {dtype_name!r}")
        if not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
            raise LoraRecipeError(f"malformed safetensors metadata for {key}")
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start or data_base + end > len(raw):
            raise LoraRecipeError(f"safetensors offsets out of bounds for {key}")
        dtype = _ST_TO_TORCH_DTYPE[dtype_name]
        slice_bytes = bytearray(raw[data_base + start : data_base + end])
        if len(slice_bytes) == 0:
            tensor = torch.empty(tuple(shape), dtype=dtype)
        elif dtype == torch.bool:
            tensor = torch.frombuffer(slice_bytes, dtype=torch.uint8).to(torch.bool).reshape(tuple(shape)).clone()
        else:
            tensor = torch.frombuffer(slice_bytes, dtype=torch.uint8).view(dtype).reshape(tuple(shape)).clone()
        tensors[key] = tensor
    return tensors


def _tensor_to_raw_bytes(tensor: torch.Tensor) -> bytes:
    cpu = tensor.detach().to("cpu").contiguous()
    if cpu.numel() == 0:
        return b""
    if cpu.dtype == torch.bool:
        return cpu.to(torch.uint8).reshape(-1).numpy().tobytes()
    return cpu.reshape(-1).view(torch.uint8).numpy().tobytes()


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
    *,
    safe_serialization: bool = False,
) -> Path:
    """Write PEFT config, LoRA tensors only, and a SHA-256 manifest.

    When ``safe_serialization`` is true, writes ``adapter_model.safetensors``
    instead of ``adapter_model.bin`` so Hugging Face PEFT loads without pickle
    warnings.
    """

    if not isinstance(base_model_name, str) or not base_model_name.strip():
        raise LoraRecipeError("base_model_name must be a non-empty string")
    if _contains_secret(base_model_name):
        raise LoraRecipeError("base_model_name contains secret-shaped text")
    target_model = getattr(model, "_halo_wrapped_model", model)
    modules = _lora_modules(target_model)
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
    weights_name = ADAPTER_SAFETENSORS_NAME if safe_serialization else ADAPTER_WEIGHTS_NAME
    weights_path = directory / weights_name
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
    if safe_serialization:
        save_safetensors(tensors, weights_path, metadata={"format": "pt"})
    else:
        torch.save(tensors, weights_path)
    manifest = {
        "files": [
            {"name": ADAPTER_CONFIG_NAME, "sha256": sha256_file(config_path)},
            {"name": weights_name, "sha256": sha256_file(weights_path)},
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
    listed_names: list[str] = []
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
        listed_names.append(name)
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
    target_model = getattr(model, "_halo_wrapped_model", model)
    if not any(isinstance(module, LoRALinear) for module in target_model.modules()):
        inject_lora_adapters(target_model, targets, rank, float(alpha), seed=seed, init=init)
    modules = _lora_modules(target_model)
    if ADAPTER_SAFETENSORS_NAME in listed_names:
        payload = load_safetensors(directory / ADAPTER_SAFETENSORS_NAME)
    elif ADAPTER_WEIGHTS_NAME in listed_names:
        payload = torch.load(directory / ADAPTER_WEIGHTS_NAME, map_location="cpu", weights_only=True)
    else:
        raise LoraRecipeError("adapter manifest lists no recognized adapter weights file")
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
    _freeze_non_lora(target_model)
    return _report(target_model)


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
