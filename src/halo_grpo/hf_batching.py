"""Hugging Face tokenization bridge, logits wrapper, and CPU smoke model.

Turns ``halo-offline-grpo-v1`` JSONL groups (prompt + 8 completions + rewards)
into right-padded causal LM batches (``input_ids``, ``target_ids``,
``attention_mask``, ``response_mask``, ``advantages``) ready for
``train_loop.run_offline_grpo_step``.

Supports two execution paths through the same interface:
1. Real Hugging Face ``AutoModelForCausalLM`` / ``AutoTokenizer`` (e.g.,
   ``Qwen/Qwen3-8B``, ``Qwen/Qwen3-4B-Instruct-2507``, ``google/gemma-3-4b-it``)
   with ``torch.bfloat16``, ``attn_implementation="sdpa"``, gradient checkpointing,
   ``enable_input_require_grads()``, and pure-PyTorch LoRA adapters.
2. Fast local ``TinyCausalLM`` + ``TinyCharTokenizer`` for CPU/Mac smoke tests
   without downloading weights or requiring ``transformers``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from halo_grpo.grader_client import strip_thinking_blocks
from halo_grpo.lora_recipe import HALO_CAUSAL_LM_TARGETS, LoraInjection, inject_lora_adapters
from halo_grpo.offline_grpo import OfflineGroup, group_relative_advantages


@dataclass(frozen=True)
class EncodedSample:
    """One shifted causal-LM training example from a prompt + completion pair."""

    input_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    response_mask: tuple[float, ...]
    attention_mask: tuple[int, ...]
    prompt_len: int
    completion_len: int
    truncated_prompt: bool
    truncated_completion: bool


@dataclass(frozen=True)
class BatchStats:
    """Diagnostics for a collated offline GRPO batch."""

    num_groups: int
    num_samples: int
    zero_variance_groups: int
    zero_variance_fraction: float
    reward_mean: float
    reward_std: float
    effective_advantage_scale: float
    truncated_prompt_count: int
    truncated_completion_count: int
    thinking_truncation_count: int
    thinking_truncation_fraction: float
    total_response_tokens: int


@dataclass(frozen=True)
class SimpleCausalLMOutput:
    """Minimal ``CausalLMOutputWithPast``-compatible container exposing ``.logits``."""

    logits: torch.Tensor


class CausalLMLogitsWrapper(nn.Module):
    """Wrap a Hugging Face ``AutoModelForCausalLM`` so forward returns a logits tensor.

    Forwards ``attention_mask`` whenever supplied and exposes
    ``_halo_wrapped_model`` so ``export_lora_adapter`` writes canonical PEFT
    keys without an extra ``model.`` prefix.
    """

    _halo_accepts_attention_mask = True

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self._halo_wrapped_model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is not None:
            output = self.model(input_ids=input_ids, attention_mask=attention_mask)
        else:
            output = self.model(input_ids=input_ids)
        logits = output if isinstance(output, torch.Tensor) else getattr(output, "logits", None)
        if not isinstance(logits, torch.Tensor):
            raise ValueError("wrapped model must return a logits tensor or an object with .logits")
        return logits


class TinyCharTokenizer:
    """Deterministic byte-level chat tokenizer with a Hugging Face-compatible API.

    Token ids: ``0`` = PAD, ``1`` = EOS, ``2..255`` = encoded UTF-8 payload bytes
    clamped into ``[2, 255]``. Used only for local CPU smoke tests and unit tests.
    """

    vocab_size: int = 256
    pad_token_id: int = 0
    eos_token_id: int = 1

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> list[int] | str:
        parts: list[str] = []
        if tools:
            parts.append("<|tools|>" + json.dumps(list(tools), sort_keys=True, separators=(",", ":")))
        for message in messages:
            role = str(message.get("role") or "")
            content = str(message.get("content") or "")
            tool_calls = message.get("tool_calls")
            if tool_calls:
                calls_blob = json.dumps(tool_calls, sort_keys=True, separators=(",", ":"))
                parts.append(f"<|{role}|>{content}<|tool_calls|>{calls_blob}<|end|>")
            else:
                parts.append(f"<|{role}|>{content}<|end|>")
        if add_generation_prompt:
            prefix = "<|assistant|><think>" if enable_thinking else "<|assistant|>"
            parts.append(prefix)
        rendered = "".join(parts)
        if not tokenize:
            return rendered
        return self.encode(rendered)

    def encode(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        return [min(255, byte + 2) for byte in raw]


class TinyCausalLM(nn.Module):
    """Compact causal LM with all 7 Qwen/Gemma LoRA target projections and ``attention_mask``."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> SimpleCausalLMOutput:
        hidden = self.embed(input_ids)
        if attention_mask is not None:
            mask = attention_mask.to(dtype=hidden.dtype).unsqueeze(-1)
            masked_hidden = hidden * mask
            denom = torch.cumsum(mask, dim=1).clamp_min(1.0)
            causal_ctx = torch.cumsum(masked_hidden, dim=1) / denom
        else:
            steps = torch.arange(1, hidden.shape[1] + 1, device=hidden.device, dtype=hidden.dtype).view(1, -1, 1)
            causal_ctx = torch.cumsum(hidden, dim=1) / steps
        attn_out = self.o_proj(self.q_proj(hidden) + self.k_proj(causal_ctx) + self.v_proj(causal_ctx))
        x = hidden + attn_out
        mlp_out = self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))
        x = x + mlp_out
        if attention_mask is not None:
            x = x * attention_mask.to(dtype=x.dtype).unsqueeze(-1)
        return SimpleCausalLMOutput(logits=self.lm_head(x))


def apply_chat_template_ids(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
) -> list[int]:
    """Call ``tokenizer.apply_chat_template`` and normalize the output to ``list[int]``.

    Handles both Qwen3 (accepts ``enable_thinking=False``) and tokenizers such
    as Gemma 3 that reject unknown template kwargs, as well as ``BatchEncoding``
    return objects in ``transformers>=4.51``.
    """

    if not hasattr(tokenizer, "apply_chat_template"):
        raise ValueError("tokenizer must provide apply_chat_template")
    msg_list = [dict(message) for message in messages]
    base_kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
    }
    attempts: list[dict[str, Any]] = []
    if tools is not None:
        attempts.append({**base_kwargs, "tools": list(tools), "enable_thinking": enable_thinking})
        attempts.append({**base_kwargs, "tools": list(tools)})
    attempts.append({**base_kwargs, "enable_thinking": enable_thinking})
    attempts.append(base_kwargs)

    last_type_error: TypeError | None = None
    rendered: Any = None
    for kwargs in attempts:
        try:
            rendered = tokenizer.apply_chat_template(msg_list, **kwargs)
            last_type_error = None
            break
        except TypeError as exc:
            last_type_error = exc
            continue
    if last_type_error is not None:
        raise last_type_error
    return _coerce_token_ids(rendered)


def encode_prompt_completion(
    tokenizer: Any,
    prompt: Sequence[Mapping[str, Any]],
    completion: Sequence[Mapping[str, Any]],
    *,
    max_prompt_length: int = 2048,
    max_completion_length: int = 2048,
    tools: Sequence[Mapping[str, Any]] | None = None,
    enable_thinking: bool = False,
) -> EncodedSample:
    """Tokenize one prompt + completion pair with left prompt / right completion truncation."""

    if max_prompt_length < 1 or max_completion_length < 1:
        raise ValueError("max_prompt_length and max_completion_length must be >= 1")
    prompt_ids = apply_chat_template_ids(
        tokenizer,
        prompt,
        tools=tools,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    full_ids = apply_chat_template_ids(
        tokenizer,
        [*prompt, *completion],
        tools=tools,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )
    if len(full_ids) >= len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
        aligned_prompt = prompt_ids
        completion_ids = full_ids[len(prompt_ids) :]
    else:
        prefix_len = _longest_common_prefix(prompt_ids, full_ids)
        aligned_prompt = full_ids[:prefix_len]
        completion_ids = full_ids[prefix_len:]

    truncated_prompt = len(aligned_prompt) > max_prompt_length
    if truncated_prompt:
        aligned_prompt = aligned_prompt[-max_prompt_length:]

    truncated_completion = len(completion_ids) > max_completion_length
    if truncated_completion:
        completion_ids = completion_ids[:max_completion_length]

    seq_ids = [*aligned_prompt, *completion_ids]
    if len(seq_ids) < 2:
        eos = getattr(tokenizer, "eos_token_id", None)
        pad = getattr(tokenizer, "pad_token_id", None)
        filler = int(eos if eos is not None else (pad if pad is not None else 0))
        seq_ids = [*seq_ids, filler]

    prompt_len = len(aligned_prompt)
    input_ids = tuple(seq_ids[:-1])
    target_ids = tuple(seq_ids[1:])
    attention_mask = tuple(1 for _ in input_ids)
    response_mask = tuple(
        1.0 if (idx + 1) >= prompt_len and (idx + 1) < (prompt_len + len(completion_ids)) else 0.0
        for idx in range(len(input_ids))
    )
    return EncodedSample(
        input_ids=input_ids,
        target_ids=target_ids,
        response_mask=response_mask,
        attention_mask=attention_mask,
        prompt_len=prompt_len,
        completion_len=len(completion_ids),
        truncated_prompt=truncated_prompt,
        truncated_completion=truncated_completion,
    )


def collate_offline_groups(
    groups: Sequence[OfflineGroup],
    tokenizer: Any,
    *,
    max_prompt_length: int = 2048,
    max_completion_length: int = 2048,
    tools: Sequence[Mapping[str, Any]] | None = None,
    enable_thinking: bool = False,
    normalize_std: bool = True,
    std_eps: float = 1e-4,
    pad_token_id: int | None = None,
    device: torch.device | str | None = None,
) -> tuple[dict[str, torch.Tensor], BatchStats]:
    """Convert ``OfflineGroup`` rows into a right-padded PyTorch batch for ``run_offline_grpo_step``.

    KL is intentionally omitted from advantage computation (``kl=None, kl_coef=0.0``)
    because ``clipped_grpo_loss`` adds ``kl_coef * k3`` directly to the token loss.
    """

    if not groups:
        raise ValueError("at least one OfflineGroup is required")

    resolved_pad = pad_token_id
    if resolved_pad is None:
        resolved_pad = getattr(tokenizer, "pad_token_id", None)
    if resolved_pad is None:
        resolved_pad = getattr(tokenizer, "eos_token_id", None)
    if resolved_pad is None:
        resolved_pad = 0
    pad_id = int(resolved_pad)

    samples: list[EncodedSample] = []
    advantages_flat: list[float] = []
    rewards_flat: list[float] = []
    zero_variance_groups = 0
    truncated_prompt_count = 0
    truncated_completion_count = 0
    thinking_truncation_count = 0

    for group in groups:
        group_adv = group_relative_advantages(
            group.rewards,
            kl=None,
            kl_coef=0.0,
            group_size=len(group.completions),
            normalize_std=normalize_std,
            std_eps=std_eps,
            loss_handles_kl=True,
        )
        if group_adv.zero_variance:
            zero_variance_groups += 1
        rewards_flat.extend(group.rewards)
        advantages_flat.extend(group_adv.advantages)
        for completion in group.completions:
            if _has_thinking_truncation(completion):
                thinking_truncation_count += 1
            encoded = encode_prompt_completion(
                tokenizer,
                group.prompt,
                completion,
                max_prompt_length=max_prompt_length,
                max_completion_length=max_completion_length,
                tools=tools,
                enable_thinking=enable_thinking,
            )
            if encoded.truncated_prompt:
                truncated_prompt_count += 1
            if encoded.truncated_completion:
                truncated_completion_count += 1
            samples.append(encoded)

    max_len = max(len(sample.input_ids) for sample in samples)
    batch_size = len(samples)
    input_tensor = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    target_tensor = torch.zeros((batch_size, max_len), dtype=torch.long)
    attn_tensor = torch.zeros((batch_size, max_len), dtype=torch.long)
    resp_tensor = torch.zeros((batch_size, max_len), dtype=torch.float32)

    total_response_tokens = 0
    for row_idx, sample in enumerate(samples):
        seq_len = len(sample.input_ids)
        input_tensor[row_idx, :seq_len] = torch.tensor(sample.input_ids, dtype=torch.long)
        target_tensor[row_idx, :seq_len] = torch.tensor(sample.target_ids, dtype=torch.long)
        attn_tensor[row_idx, :seq_len] = torch.tensor(sample.attention_mask, dtype=torch.long)
        resp_tensor[row_idx, :seq_len] = torch.tensor(sample.response_mask, dtype=torch.float32)
        total_response_tokens += int(sum(sample.response_mask))

    adv_tensor = torch.tensor(advantages_flat, dtype=torch.float32)
    batch: dict[str, torch.Tensor] = {
        "input_ids": input_tensor,
        "target_ids": target_tensor,
        "attention_mask": attn_tensor,
        "response_mask": resp_tensor,
        "advantages": adv_tensor,
    }
    if device is not None:
        target_device = torch.device(device)
        batch = {key: tensor.to(target_device) for key, tensor in batch.items()}

    reward_mean = sum(rewards_flat) / len(rewards_flat)
    reward_var = sum((value - reward_mean) ** 2 for value in rewards_flat) / len(rewards_flat)
    reward_std = math.sqrt(reward_var)
    eff_adv_scale = sum(abs(value) for value in advantages_flat) / len(advantages_flat)
    stats = BatchStats(
        num_groups=len(groups),
        num_samples=batch_size,
        zero_variance_groups=zero_variance_groups,
        zero_variance_fraction=zero_variance_groups / float(len(groups)),
        reward_mean=reward_mean,
        reward_std=reward_std,
        effective_advantage_scale=eff_adv_scale,
        truncated_prompt_count=truncated_prompt_count,
        truncated_completion_count=truncated_completion_count,
        thinking_truncation_count=thinking_truncation_count,
        thinking_truncation_fraction=thinking_truncation_count / float(batch_size),
        total_response_tokens=total_response_tokens,
    )
    return batch, stats


def load_hf_model_and_tokenizer(
    model_name_or_path: str,
    *,
    attn_implementation: str = "sdpa",
    torch_dtype: torch.dtype = torch.bfloat16,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    lora_target_modules: Sequence[str] = HALO_CAUSAL_LM_TARGETS,
    seed: int = 42,
    gradient_checkpointing: bool = True,
    device: torch.device | str | None = None,
    trust_remote_code: bool = False,
) -> tuple[CausalLMLogitsWrapper, Any, LoraInjection]:
    """Load a real Hugging Face causal LM + tokenizer, enable checkpointing, and inject LoRA."""

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required for Hugging Face model loading (install transformers>=4.51.0)"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        if getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code,
    )
    if getattr(model, "config", None) is not None and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    if device is not None:
        model = model.to(torch.device(device))

    injection = inject_lora_adapters(
        model,
        target_modules=tuple(lora_target_modules),
        r=lora_r,
        alpha=lora_alpha,
        seed=seed,
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return CausalLMLogitsWrapper(model), tokenizer, injection


def build_tiny_smoke_model_and_tokenizer(
    *,
    lora_r: int = 4,
    lora_alpha: float = 8.0,
    lora_target_modules: Sequence[str] = HALO_CAUSAL_LM_TARGETS,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
    vocab_size: int = 256,
    hidden_size: int = 32,
) -> tuple[CausalLMLogitsWrapper, TinyCharTokenizer, LoraInjection]:
    """Build a tiny local causal LM + tokenizer exercising the exact HF/LoRA/SDPA code path on CPU."""

    torch.manual_seed(seed)
    base = TinyCausalLM(vocab_size=vocab_size, hidden_size=hidden_size).to(dtype=dtype)
    if device is not None:
        base = base.to(torch.device(device))
    injection = inject_lora_adapters(
        base,
        target_modules=tuple(lora_target_modules),
        r=lora_r,
        alpha=lora_alpha,
        seed=seed,
    )
    return CausalLMLogitsWrapper(base), TinyCharTokenizer(), injection


def _coerce_token_ids(rendered: Any) -> list[int]:
    if isinstance(rendered, Mapping):
        if "input_ids" not in rendered:
            raise ValueError("apply_chat_template mapping missing input_ids")
        rendered = rendered["input_ids"]
    elif hasattr(rendered, "input_ids"):
        rendered = rendered.input_ids
    if isinstance(rendered, torch.Tensor):
        if rendered.ndim == 2 and rendered.shape[0] == 1:
            rendered = rendered[0]
        return [int(value) for value in rendered.tolist()]
    if isinstance(rendered, Sequence) and not isinstance(rendered, (str, bytes)):
        if rendered and isinstance(rendered[0], Sequence) and not isinstance(rendered[0], (str, bytes)):
            rendered = rendered[0]
        return [int(value) for value in rendered]
    raise ValueError(f"unsupported apply_chat_template output type: {type(rendered).__name__}")


def _longest_common_prefix(left: Sequence[int], right: Sequence[int]) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def _has_thinking_truncation(completion: Sequence[Mapping[str, Any]]) -> bool:
    for message in completion:
        if str(message.get("role") or "").lower() != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str) and content:
            _, truncated = strip_thinking_blocks(content)
            if truncated:
                return True
    return False
