"""One offline GRPO step and an atomic checkpoint.

Plain PyTorch only. The same step runs on CUDA and ROCm. This module does not
import Unsloth or flash-attn, does not read the environment, and does not
download weights. The policy and the reference model must return logits of
shape [batch, time, vocab] for integer ``input_ids``.

``old_logprobs`` may be omitted. The step then detaches the current policy
log-probs, so the importance ratio starts at 1. Reference parameters must not
sit in the optimizer.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from halo_grpo.grpo_loss import clipped_grpo_loss, masked_log_probs_from_logits

CHECKPOINT_NAME = "offline_grpo.pt"
CHECKPOINT_SCHEMA = "halo-offline-grpo-step-v1"


@dataclass(frozen=True)
class OfflineGrpoStepConfig:
    """Knobs for a single accumulated step and its checkpoint."""

    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    clip_eps: float = 0.2
    kl_coef: float = 0.04
    lr: float = 5e-6
    seed: int = 0
    checkpoint_dir: str = ""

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


@dataclass(frozen=True)
class OfflineGrpoStepResult:
    """Diagnostics from one optimizer step."""

    loss: float
    clip_fraction: float
    mean_kl: float
    grad_norm: float
    step: int
    weights_sha256: str


def run_offline_grpo_step(
    model: nn.Module,
    ref_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor] | list[dict[str, torch.Tensor]] | tuple[dict[str, torch.Tensor], ...],
    cfg: OfflineGrpoStepConfig,
) -> OfflineGrpoStepResult:
    """Backprop one accumulated offline GRPO step, clip grads, and save.

    If ``checkpoint_dir`` already holds a checkpoint, that file is loaded
    first and its SHA-256 is checked. The saved step counter is the number of
    completed steps after this call.
    """

    _reject_shared_parameters(model, ref_model, optimizer)
    directory = Path(cfg.checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    completed = 0
    if _checkpoint_path(directory).is_file():
        completed = load_offline_grpo_checkpoint(model, optimizer, directory)
    for group in optimizer.param_groups:
        group["lr"] = cfg.lr
    torch.manual_seed(cfg.seed + completed)
    micros = _microbatches(batch, cfg.grad_accum_steps)
    device = next(model.parameters()).device
    was_training = model.training
    model.train()
    ref_model.eval()
    optimizer.zero_grad(set_to_none=True)
    loss_total = 0.0
    clip_total = 0.0
    kl_total = 0.0
    try:
        for micro in micros:
            output = _forward_micro(model, ref_model, micro, device, cfg)
            if not torch.isfinite(output.loss):
                raise ValueError("GRPO loss is not finite")
            (output.loss / cfg.grad_accum_steps).backward()
            loss_total += float(output.loss.detach())
            clip_total += float(output.clip_fraction.detach())
            kl_total += float(output.mean_kl.detach())
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
            list(model.parameters()),
            cfg.max_grad_norm,
            error_if_nonfinite=True,
        )
        grad_norm = float(grad_norm_tensor)
        optimizer.step()
    finally:
        model.train(was_training)
    digest = weights_sha256(model)
    completed += 1
    _save_checkpoint(model, optimizer, completed, digest, directory)
    count = float(len(micros))
    return OfflineGrpoStepResult(
        loss=loss_total / count,
        clip_fraction=clip_total / count,
        mean_kl=kl_total / count,
        grad_norm=grad_norm,
        step=completed,
        weights_sha256=digest,
    )


def load_offline_grpo_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    checkpoint_dir: str | Path,
) -> int:
    """Load weights, optimizer state, and the step counter.

    The stored SHA-256 is recomputed from the payload before the modules are
    touched. A mismatch raises ``ValueError`` and leaves ``model`` as it was.
    """

    path = _checkpoint_path(Path(checkpoint_dir))
    if not path.is_file():
        raise ValueError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("checkpoint schema is not recognized")
    claimed = payload.get("weights_sha256")
    actual = _sha256_state(payload["model"])
    if not isinstance(claimed, str) or actual != claimed:
        raise ValueError("checkpoint SHA-256 does not match the stored weights")
    step = payload["step"]
    if type(step) is not int or step < 1:
        raise ValueError("checkpoint step counter must be an integer >= 1")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    rng = payload.get("rng_state")
    if isinstance(rng, torch.Tensor):
        torch.set_rng_state(rng.cpu())
    loaded = weights_sha256(model)
    if loaded != claimed:
        raise ValueError("loaded weights do not match the checkpoint SHA-256")
    return step


def weights_sha256(model: nn.Module) -> str:
    """SHA-256 of the named parameters, in sorted-name order."""

    return _sha256_state(model.state_dict())


def _forward_micro(model, ref_model, micro, device, cfg):
    inputs = micro["input_ids"].to(device)
    targets = micro["target_ids"].to(device)
    mask = micro["response_mask"].to(device)
    advantages = micro["advantages"].to(device)
    if inputs.dtype != torch.long or targets.dtype != torch.long:
        raise ValueError("input_ids and target_ids must be torch.long")
    policy_logits = model(inputs)
    if not isinstance(policy_logits, torch.Tensor):
        raise ValueError("model must return a logits tensor")
    policy_logprobs = masked_log_probs_from_logits(policy_logits, targets, mask)
    with torch.no_grad():
        ref_logits = ref_model(inputs)
        if not isinstance(ref_logits, torch.Tensor):
            raise ValueError("ref_model must return a logits tensor")
        ref_logprobs = masked_log_probs_from_logits(ref_logits, targets, mask)
    old = micro.get("old_logprobs")
    if old is None:
        old_logprobs = policy_logprobs.detach()
    else:
        old_logprobs = old.to(device)
    return clipped_grpo_loss(
        policy_logprobs,
        old_logprobs,
        ref_logprobs,
        advantages,
        mask,
        clip_eps=cfg.clip_eps,
        kl_coef=cfg.kl_coef,
    )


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


def _reject_shared_parameters(model, ref_model, optimizer) -> None:
    policy_ids = {id(param) for param in model.parameters()}
    ref_ids = {id(param) for param in ref_model.parameters()}
    if policy_ids & ref_ids:
        raise ValueError("reference model must not share parameters with the policy")
    for group in optimizer.param_groups:
        for param in group["params"]:
            if id(param) in ref_ids:
                raise ValueError("optimizer includes reference parameters")


def _checkpoint_path(directory: Path) -> Path:
    return directory / CHECKPOINT_NAME


def _save_checkpoint(model, optimizer, step: int, digest: str, directory: Path) -> None:
    path = _checkpoint_path(directory)
    temporary = path.with_suffix(".pt.tmp")
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "step": step,
        "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "weights_sha256": digest,
        "rng_state": torch.get_rng_state(),
    }
    torch.save(payload, temporary)
    with temporary.open("rb+") as handle:
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _sha256_state(state: dict) -> str:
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
        digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()
