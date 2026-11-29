"""One offline GRPO step and an atomic trainable-only checkpoint.

Plain PyTorch only. The same step runs on CPU, CUDA, and ROCm. This module
does not import Unsloth or flash-attn, does not read the environment, and does
not download weights.

Both raw-tensor models and Hugging Face ``CausalLMOutputWithPast`` models (any
object exposing a ``.logits`` tensor) are supported, and ``attention_mask`` is
forwarded whenever present in the microbatch and accepted by the model.

When ``ref_model`` is ``None`` and the policy carries injected ``LoRALinear``
adapters, the frozen base weights act as the reference model inside a
``disable_lora_adapters`` context (zero extra VRAM copy).

Checkpoints hash and serialize trainable parameters only (e.g., ~40 MB for
rank-16 LoRA on an 8B model rather than 16 GB of frozen base weights), use
dtype-agnostic raw-byte SHA-256 so ``torch.bfloat16`` never crashes, verify
per-arm metadata before resuming, and make resume strictly opt-in.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from halo_grpo.grpo_loss import clipped_grpo_loss, masked_log_probs_from_logits
from halo_grpo.lora_recipe import LoRALinear, disable_lora_adapters

CHECKPOINT_NAME = "offline_grpo.pt"
CHECKPOINT_SCHEMA_V1 = "halo-offline-grpo-step-v1"
CHECKPOINT_SCHEMA = "halo-offline-grpo-step-v2"
_ACCEPTED_SCHEMAS = frozenset({CHECKPOINT_SCHEMA_V1, CHECKPOINT_SCHEMA})
_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class OfflineGrpoStepConfig:
    """Knobs for a single accumulated step and its isolated checkpoint."""

    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    clip_eps: float = 0.2
    kl_coef: float = 0.04
    lr: float = 2e-5
    seed: int = 0
    checkpoint_dir: str = ""
    save_steps: int = 1
    resume: bool = False
    trainable_only: bool = True
    arm: str | None = None
    model_name_or_path: str | None = None
    model_revision: str | None = None
    config_sha256: str | None = None

    def __post_init__(self) -> None:
        if type(self.grad_accum_steps) is not int or self.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be an integer >= 1")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be > 0")
        if not 0.0 < self.clip_eps < 1.0:
            raise ValueError("clip_eps must be inside (0, 1)")
        if self.kl_coef < 0:
            raise ValueError("kl_coef must be >= 0")
        if self.lr <= 0:
            raise ValueError("lr must be > 0")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be an integer >= 0")
        if not str(self.checkpoint_dir).strip():
            raise ValueError("checkpoint_dir is required")
        if type(self.save_steps) is not int or self.save_steps < 1:
            raise ValueError("save_steps must be an integer >= 1")
        if not isinstance(self.resume, bool):
            raise ValueError("resume must be a boolean")
        if not isinstance(self.trainable_only, bool):
            raise ValueError("trainable_only must be a boolean")


@dataclass(frozen=True)
class OfflineGrpoStepResult:
    """Diagnostics from one optimizer step."""

    loss: float
    clip_fraction: float
    mean_kl: float
    grad_norm: float
    step: int
    weights_sha256: str
    checkpoint_saved: bool = True
    tokens_processed: int = 0


def slugify(text: str) -> str:
    """Convert an arm name or Hugging Face model id into a safe directory slug."""

    cleaned = _SLUG_RE.sub("-", text.strip().lower()).strip("-")
    if not cleaned:
        raise ValueError(f"cannot build slug from empty value: {text!r}")
    return cleaned


def resolve_arm_checkpoint_dir(
    base_dir: str | Path,
    *,
    arm: str,
    model_name_or_path: str,
    seed: int,
) -> Path:
    """Build a strictly per-arm isolated checkpoint directory: ``<base>/<arm>-<model>-seed<seed>``."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be an integer >= 0")
    arm_slug = slugify(arm)
    model_slug = slugify(model_name_or_path)
    return Path(base_dir) / f"{arm_slug}-{model_slug}-seed{seed}"


def config_sha256(cfg: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 of a run configuration mapping."""

    canonical = json.dumps(dict(cfg), sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return CPU tensors for parameters with ``requires_grad=True``.

    Falls back to the full ``state_dict`` only when no parameter is trainable.
    """

    trainable = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    if trainable:
        return trainable
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


def run_offline_grpo_step(
    model: nn.Module,
    ref_model: nn.Module | None,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor] | list[dict[str, torch.Tensor]] | tuple[dict[str, torch.Tensor], ...],
    cfg: OfflineGrpoStepConfig,
    *,
    current_step: int = 0,
    force_save: bool = False,
) -> OfflineGrpoStepResult:
    """Backprop one accumulated offline GRPO step, clip grads, and optionally save.

    Resume is strictly opt-in via ``cfg.resume=True`` and is performed at most
    once (when ``current_step == 0``), verifying ``arm``, ``model_name_or_path``,
    and ``config_sha256`` before mutating any state. Checkpoints are written
    only when ``force_save`` is true or ``completed % cfg.save_steps == 0``.
    """

    if type(current_step) is not int or current_step < 0:
        raise ValueError("current_step must be an integer >= 0")
    if ref_model is None:
        _require_lora_base_ref(model, optimizer)
    else:
        _reject_shared_parameters(model, ref_model, optimizer)

    directory = Path(cfg.checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    completed = current_step
    resumed = False
    ckpt_path = _checkpoint_path(directory)
    if current_step == 0 and ckpt_path.is_file():
        if cfg.resume:
            completed = load_offline_grpo_checkpoint(
                model,
                optimizer,
                directory,
                expected_arm=cfg.arm,
                expected_model=cfg.model_name_or_path,
                expected_config_sha256=cfg.config_sha256,
            )
            resumed = True
        else:
            _guard_against_cross_arm_overwrite(
                ckpt_path,
                arm=cfg.arm,
                model_name_or_path=cfg.model_name_or_path,
            )

    for group in optimizer.param_groups:
        group["lr"] = cfg.lr
    if not resumed:
        torch.manual_seed(cfg.seed + completed)

    micros = _microbatches(batch, cfg.grad_accum_steps)
    device = next(model.parameters()).device
    was_training = model.training
    model.train()
    if ref_model is not None:
        ref_model.eval()
    optimizer.zero_grad(set_to_none=True)

    loss_total = 0.0
    clip_total = 0.0
    kl_total = 0.0
    tokens_total = 0
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if not trainable_params:
        raise ValueError("model has no trainable parameters")

    try:
        for micro in micros:
            output, micro_tokens = _forward_micro(model, ref_model, micro, device, cfg)
            if not torch.isfinite(output.loss):
                raise ValueError("GRPO loss is not finite")
            (output.loss / cfg.grad_accum_steps).backward()
            loss_total += float(output.loss.detach())
            clip_total += float(output.clip_fraction.detach())
            kl_total += float(output.mean_kl.detach())
            tokens_total += micro_tokens
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
            trainable_params,
            cfg.max_grad_norm,
            error_if_nonfinite=True,
        )
        grad_norm = float(grad_norm_tensor)
        optimizer.step()
    finally:
        model.train(was_training)

    completed += 1
    should_save = bool(force_save or (completed % cfg.save_steps == 0))
    digest = weights_sha256(model, trainable_only=cfg.trainable_only)
    if should_save:
        _save_checkpoint(model, optimizer, completed, digest, directory, cfg)
    count = float(len(micros))
    return OfflineGrpoStepResult(
        loss=loss_total / count,
        clip_fraction=clip_total / count,
        mean_kl=kl_total / count,
        grad_norm=grad_norm,
        step=completed,
        weights_sha256=digest,
        checkpoint_saved=should_save,
        tokens_processed=tokens_total,
    )


def load_offline_grpo_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    checkpoint_dir: str | Path,
    *,
    expected_arm: str | None = None,
    expected_model: str | None = None,
    expected_config_sha256: str | None = None,
) -> int:
    """Load weights, optimizer state, and the step counter.

    Verifies metadata (``arm``, ``model_name_or_path``, ``config_sha256``) and
    the stored SHA-256 before mutating ``model`` or ``optimizer``. Any mismatch
    raises ``ValueError`` and leaves the model untouched.
    """

    path = _checkpoint_path(Path(checkpoint_dir))
    if not path.is_file():
        raise ValueError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") not in _ACCEPTED_SCHEMAS:
        raise ValueError("checkpoint schema is not recognized")
    _check_metadata_match(
        payload,
        expected_arm=expected_arm,
        expected_model=expected_model,
        expected_config_sha256=expected_config_sha256,
    )
    stored_state = payload.get("model")
    if not isinstance(stored_state, dict) or not stored_state:
        raise ValueError("checkpoint model state must be a non-empty mapping")
    claimed = payload.get("weights_sha256")
    actual = _sha256_state(stored_state)
    if not isinstance(claimed, str) or actual != claimed:
        raise ValueError("checkpoint SHA-256 does not match the stored weights")
    step = payload.get("step")
    if type(step) is not int or step < 1:
        raise ValueError("checkpoint step counter must be an integer >= 1")

    trainable_only = bool(payload.get("trainable_only", False))
    if trainable_only:
        _load_trainable_state_strict(model, stored_state)
    else:
        model.load_state_dict(stored_state)
    optimizer.load_state_dict(payload["optimizer"])
    rng = payload.get("rng_state")
    if isinstance(rng, torch.Tensor):
        torch.set_rng_state(rng.cpu())
    loaded = weights_sha256(model, trainable_only=trainable_only)
    if loaded != claimed:
        raise ValueError("loaded weights do not match the checkpoint SHA-256")
    return step


def weights_sha256(model: nn.Module, *, trainable_only: bool = True) -> str:
    """Dtype-agnostic SHA-256 of parameter bytes in sorted-name order."""

    state = trainable_state_dict(model) if trainable_only else model.state_dict()
    return _sha256_state(state)


def _forward_micro(
    model: nn.Module,
    ref_model: nn.Module | None,
    micro: Mapping[str, torch.Tensor],
    device: torch.device,
    cfg: OfflineGrpoStepConfig,
):
    inputs = micro["input_ids"].to(device)
    targets = micro["target_ids"].to(device)
    mask = micro["response_mask"].to(device)
    advantages = micro["advantages"].to(device)
    attention_mask_raw = micro.get("attention_mask")
    attention_mask = attention_mask_raw.to(device) if attention_mask_raw is not None else None
    if inputs.dtype != torch.long or targets.dtype != torch.long:
        raise ValueError("input_ids and target_ids must be torch.long")

    policy_logits = _call_model_logits(model, inputs, attention_mask, label="model")
    policy_logprobs = masked_log_probs_from_logits(policy_logits, targets, mask)

    with torch.no_grad():
        if ref_model is None:
            was_train = model.training
            model.eval()
            try:
                with disable_lora_adapters(model):
                    ref_logits = _call_model_logits(model, inputs, attention_mask, label="ref_model")
            finally:
                model.train(was_train)
        else:
            ref_logits = _call_model_logits(ref_model, inputs, attention_mask, label="ref_model")
        ref_logprobs = masked_log_probs_from_logits(ref_logits, targets, mask)

    old = micro.get("old_logprobs")
    if old is None:
        old_logprobs = policy_logprobs.detach()
    else:
        old_logprobs = old.to(device)
    loss_out = clipped_grpo_loss(
        policy_logprobs,
        old_logprobs,
        ref_logprobs,
        advantages,
        mask,
        clip_eps=cfg.clip_eps,
        kl_coef=cfg.kl_coef,
    )
    tokens = int(mask.to(dtype=torch.bool).sum().item())
    return loss_out, tokens


def _call_model_logits(
    model: nn.Module,
    inputs: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    label: str,
) -> torch.Tensor:
    if attention_mask is not None and _accepts_attention_mask(model):
        output = model(inputs, attention_mask=attention_mask)
    else:
        output = model(inputs)
    if isinstance(output, torch.Tensor):
        return output
    logits = getattr(output, "logits", None)
    if isinstance(logits, torch.Tensor):
        return logits
    raise ValueError(f"{label} must return a logits tensor")


def _accepts_attention_mask(model: nn.Module) -> bool:
    cached = getattr(model, "_halo_accepts_attention_mask", None)
    if isinstance(cached, bool):
        return cached
    target = model.forward if hasattr(model, "forward") else model
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == "attention_mask" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _microbatches(batch, steps: int) -> list[dict[str, torch.Tensor]]:
    if isinstance(batch, (list, tuple)):
        if len(batch) != steps:
            raise ValueError("a list batch must contain grad_accum_steps microbatches")
        return [dict(item) for item in batch]
    if not isinstance(batch, dict):
        raise ValueError("batch must be a dict or a list of dicts")
    rows = batch["input_ids"].shape[0]
    if rows % steps != 0:
        raise ValueError("batch size must be divisible by grad_accum_steps")
    width = rows // steps
    pieces: list[dict[str, torch.Tensor]] = []
    for index in range(steps):
        start = index * width
        stop = start + width
        piece: dict[str, torch.Tensor] = {}
        for key, value in batch.items():
            if torch.is_tensor(value) and value.shape[:1] == (rows,):
                piece[key] = value[start:stop]
            else:
                piece[key] = value
        pieces.append(piece)
    return pieces


def _reject_shared_parameters(model: nn.Module, ref_model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    policy_ids = {id(param) for param in model.parameters()}
    ref_ids = {id(param) for param in ref_model.parameters()}
    if policy_ids & ref_ids:
        raise ValueError("reference model must not share parameters with the policy")
    for group in optimizer.param_groups:
        for param in group["params"]:
            if id(param) in ref_ids:
                raise ValueError("optimizer includes reference parameters")


def _require_lora_base_ref(model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    has_lora = any(isinstance(module, LoRALinear) for module in model.modules())
    if not has_lora:
        raise ValueError("ref_model=None requires injected LoRALinear adapters on model")
    lora_param_ids: set[int] = set()
    for name, param in model.named_parameters():
        if name.endswith("lora_A") or name.endswith("lora_B"):
            lora_param_ids.add(id(param))
        elif param.requires_grad:
            raise ValueError(f"non-LoRA base parameter {name!r} must be frozen when ref_model is None")
    for group in optimizer.param_groups:
        for param in group["params"]:
            if id(param) not in lora_param_ids:
                raise ValueError("optimizer includes frozen base parameters while using LoRA-disabled reference")


def _load_trainable_state_strict(model: nn.Module, stored_state: Mapping[str, torch.Tensor]) -> None:
    current_trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if not current_trainable:
        current_trainable = dict(model.named_parameters())
    if set(stored_state) != set(current_trainable):
        missing = sorted(set(current_trainable) - set(stored_state))
        unexpected = sorted(set(stored_state) - set(current_trainable))
        raise ValueError(
            f"trainable checkpoint keys do not match model (missing={missing[:5]}, unexpected={unexpected[:5]})"
        )
    for name, tensor in stored_state.items():
        if not torch.is_tensor(tensor):
            raise ValueError(f"checkpoint entry {name!r} is not a tensor")
        target = current_trainable[name]
        if tuple(tensor.shape) != tuple(target.shape):
            raise ValueError(
                f"checkpoint tensor shape mismatch for {name!r}: expected {tuple(target.shape)}, got {tuple(tensor.shape)}"
            )
    with torch.no_grad():
        for name, tensor in stored_state.items():
            target = current_trainable[name]
            target.copy_(tensor.to(dtype=target.dtype, device=target.device))


def _check_metadata_match(
    payload: Mapping[str, Any],
    *,
    expected_arm: str | None,
    expected_model: str | None,
    expected_config_sha256: str | None,
) -> None:
    if expected_arm is not None:
        stored_arm = payload.get("arm")
        if stored_arm != expected_arm:
            raise ValueError(
                f"checkpoint arm mismatch: expected {expected_arm!r}, found {stored_arm!r}"
            )
    if expected_model is not None:
        stored_model = payload.get("model_name_or_path")
        if stored_model != expected_model:
            raise ValueError(
                f"checkpoint model mismatch: expected {expected_model!r}, found {stored_model!r}"
            )
    if expected_config_sha256 is not None:
        stored_cfg = payload.get("config_sha256")
        if stored_cfg != expected_config_sha256:
            raise ValueError(
                f"checkpoint config_sha256 mismatch: expected {expected_config_sha256!r}, found {stored_cfg!r}"
            )


def _guard_against_cross_arm_overwrite(
    path: Path,
    *,
    arm: str | None,
    model_name_or_path: str | None,
) -> None:
    if arm is None and model_name_or_path is None:
        return
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return
    if not isinstance(payload, dict):
        return
    stored_arm = payload.get("arm")
    stored_model = payload.get("model_name_or_path")
    if arm is not None and stored_arm is not None and stored_arm != arm:
        raise ValueError(
            f"refusing cross-arm checkpoint contamination: directory holds arm {stored_arm!r}, current arm is {arm!r}"
        )
    if model_name_or_path is not None and stored_model is not None and stored_model != model_name_or_path:
        raise ValueError(
            f"refusing cross-model checkpoint contamination: directory holds {stored_model!r}, current model is {model_name_or_path!r}"
        )


def _checkpoint_path(directory: Path) -> Path:
    return directory / CHECKPOINT_NAME


def _save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    digest: str,
    directory: Path,
    cfg: OfflineGrpoStepConfig,
) -> None:
    path = _checkpoint_path(directory)
    temporary = path.with_suffix(".pt.tmp")
    model_state = (
        trainable_state_dict(model)
        if cfg.trainable_only
        else {key: value.detach().cpu() for key, value in model.state_dict().items()}
    )
    payload: dict[str, Any] = {
        "schema": CHECKPOINT_SCHEMA,
        "step": step,
        "trainable_only": cfg.trainable_only,
        "arm": cfg.arm,
        "model_name_or_path": cfg.model_name_or_path,
        "model_revision": cfg.model_revision,
        "config_sha256": cfg.config_sha256,
        "model": model_state,
        "optimizer": optimizer.state_dict(),
        "weights_sha256": digest,
        "rng_state": torch.get_rng_state(),
    }
    torch.save(payload, temporary)
    with temporary.open("rb+") as handle:
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _sha256_state(state: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key]
        if not torch.is_tensor(tensor):
            raise ValueError(f"state entry {key} is not a tensor")
        cpu = tensor.detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(cpu.dtype).encode("utf-8"))
        digest.update(b"\0")
        digest.update(",".join(str(size) for size in cpu.shape).encode("utf-8"))
        digest.update(b"\0")
        digest.update(_tensor_bytes(cpu))
    return digest.hexdigest()


def _tensor_bytes(cpu: torch.Tensor) -> bytes:
    """Dtype-agnostic raw byte view that handles ``torch.bfloat16`` cleanly."""

    if cpu.numel() == 0:
        return b""
    if cpu.dtype == torch.bool:
        return cpu.to(torch.uint8).reshape(-1).numpy().tobytes()
    return cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
