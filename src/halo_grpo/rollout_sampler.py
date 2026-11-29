"""Sample groups of eight chat completions and export offline GRPO JSONL.

Each completion is one OpenAI-compatible ``POST /v1/chat/completions`` with its
own seed. ``MockRolloutProvider`` stays on this machine: it does not open a
socket and it does not read the environment. Rewards written into the JSONL
are caller-supplied. This module does not measure them and does not invent
benchmark scores.

The seed for completion ``k`` of prompt ``i`` is

    (base_seed + i * 8 + k) mod 2**31

HTTP 429, 500, and 503 use exponential backoff, capped, with a numeric
``Retry-After`` honored up to that same cap. Other HTTP statuses fail once.
The API key is sent only as a request header and is never copied into a row,
a repr, or an error string.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from halo_grpo.offline_grpo import (
    COMPLETIONS_PER_GROUP,
    SCHEMA_NAME,
    TrajectorySchemaError as OfflineSchemaError,
    parse_group,
)

GROUP_SIZE = COMPLETIONS_PER_GROUP
REDACTION = "[REDACTED]"
REWARD_ORIGIN = "caller-supplied"
_SEED_MODULUS = 2**31
_RETRY_STATUSES = frozenset({429, 500, 503})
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


class RolloutSamplerError(ValueError):
    """The sampler could not build a valid eight-completion group."""


class RolloutGroupError(RolloutSamplerError):
    """A prompt, completion, or reward vector is not an offline group of eight."""


class RolloutSecretError(RolloutSamplerError):
    """Secret-shaped text would have been written into a row or an error."""


class ChatTransport(Protocol):
    """POST a raw body. Tests supply a fake. The urllib transport is the live one."""

    def post(
        self,
        url: str,
        headers: Mapping[str, str],
        body: bytes,
        timeout_s: float,
    ) -> "HttpResult":
        """Return the status, body, and headers. Do not raise for HTTP errors."""


@dataclass(frozen=True)
class HttpResult:
    status: int
    body: bytes
    headers: Mapping[str, str]


@dataclass(frozen=True)
class TokenLogprob:
    token: str
    logprob: float


@dataclass(frozen=True)
class RawCompletion:
    """One provider response, before the sampler attaches seed metadata."""

    content: str
    tool_calls: tuple[dict[str, Any], ...]
    token_logprobs: tuple[TokenLogprob, ...]
    finish_reason: str


@dataclass(frozen=True)
class CompletionSample:
    index: int
    seed: int
    message: dict[str, Any]
    temperature: float
    top_p: float
    model: str
    token_logprobs: tuple[TokenLogprob, ...]
    finish_reason: str


@dataclass(frozen=True)
class RolloutGroup:
    """Eight completions for one prompt. Rewards stay caller-supplied."""

    label: str
    prompt: tuple[dict[str, Any], ...]
    completions: tuple[CompletionSample, ...]
    rewards: tuple[float, ...]
    synthetic: bool
    dry_run_only: bool
    model: str
    temperature: float
    top_p: float
    redaction_count: int

    def __post_init__(self) -> None:
        if len(self.completions) != GROUP_SIZE:
            raise RolloutGroupError(f"group must hold {GROUP_SIZE} completions")
        if len(self.rewards) != GROUP_SIZE:
            raise RolloutGroupError(f"rewards must hold {GROUP_SIZE} caller-supplied numbers")
        if self.synthetic != self.dry_run_only:
            raise RolloutGroupError("synthetic and dry_run_only must both be true or both be false")
        indexes = [sample.index for sample in self.completions]
        if indexes != list(range(GROUP_SIZE)):
            raise RolloutGroupError("completion indexes must be 0..7 in order")


class UrllibTransport:
    """Real HTTP POST. Unit tests must not construct this."""

    def post(
        self,
        url: str,
        headers: Mapping[str, str],
        body: bytes,
        timeout_s: float,
    ) -> HttpResult:
        request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                payload = response.read()
                status = int(getattr(response, "status", 200))
                return HttpResult(status, payload, _header_map(response.headers))
        except urllib.error.HTTPError as exc:
            detail = exc.read()
            return HttpResult(int(exc.code), detail, _header_map(exc.headers))
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, TimeoutError):
                raise TimeoutError(str(reason)) from exc
            raise ConnectionError("chat completion connection failed") from exc


class MockRolloutProvider:
    """Deterministic offline completions. No socket and no environment read."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __repr__(self) -> str:
        return f"MockRolloutProvider(calls={len(self.calls)})"

    def redaction_literals(self) -> tuple[str, ...]:
        return ()

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        model: str,
        temperature: float,
        top_p: float,
        seed: int,
        timeout_s: float,
    ) -> RawCompletion:
        del timeout_s
        fingerprint = _mock_fingerprint(messages, model, temperature, top_p, seed)
        text = f"offline-mock:{fingerprint}"
        self.calls.append(
            {
                "model": model,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
                "messages": [dict(message) for message in messages],
            }
        )
        logprob = -((seed % 50) + 1) / 100.0
        return RawCompletion(
            content=text,
            tool_calls=(),
            token_logprobs=(TokenLogprob(token=text, logprob=logprob),),
            finish_reason="stop",
        )


class HttpChatProvider:
    """OpenAI-compatible ``/v1/chat/completions`` with capped exponential backoff."""

    def __init__(
        self,
        base_url: str,
        transport: ChatTransport,
        *,
        api_key: str | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        max_retries: int = 4,
        base_delay_s: float = 0.25,
        max_delay_s: float = 8.0,
        timeout_s: float = 30.0,
        enable_thinking: bool = False,
        max_tokens: int | None = None,
    ) -> None:
        self.base_url = chat_completions_url(base_url)
        self.transport = transport
        self._api_key = api_key
        self.sleeper = sleeper
        self.max_retries = max_retries
        self.base_delay_s = base_delay_s
        self.max_delay_s = max_delay_s
        self.timeout_s = timeout_s
        if not isinstance(enable_thinking, bool):
            raise RolloutSamplerError("enable_thinking must be a boolean")
        self.enable_thinking = enable_thinking
        if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1):
            raise RolloutSamplerError("max_tokens must be a positive integer when set")
        self.max_tokens = max_tokens
        if max_retries < 0:
            raise RolloutSamplerError("max_retries must be >= 0")
        if base_delay_s < 0 or max_delay_s < 0:
            raise RolloutSamplerError("backoff delays must be >= 0")
        if timeout_s <= 0:
            raise RolloutSamplerError("timeout_s must be > 0")
        if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
            raise RolloutSamplerError("api_key must be a non-empty string when set")

    def __repr__(self) -> str:
        return f"HttpChatProvider(base_url={self.base_url!r}, has_api_key={self._api_key is not None})"

    def redaction_literals(self) -> tuple[str, ...]:
        if self._api_key and len(self._api_key) >= 8:
            return (self._api_key,)
        return ()

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        model: str,
        temperature: float,
        top_p: float,
        seed: int,
        timeout_s: float | None = None,
    ) -> RawCompletion:
        body: dict[str, Any] = {
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
            "logprobs": True,
            "messages": [dict(message) for message in messages],
            "model": model,
            "n": 1,
            "seed": seed,
            "temperature": temperature,
            "top_logprobs": 0,
            "top_p": top_p,
        }
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        wait_s = self.timeout_s if timeout_s is None else timeout_s
        last_status = 0
        for attempt in range(self.max_retries + 1):
            try:
                result = self.transport.post(self.base_url, headers, payload, wait_s)
            except (TimeoutError, ConnectionError) as exc:
                raise RolloutSamplerError("chat completion transport failed") from exc
            last_status = result.status
            if result.status == 200:
                return _parse_chat_response(result.body)
            if result.status not in _RETRY_STATUSES or attempt == self.max_retries:
                raise RolloutSamplerError(f"chat completion failed with HTTP {result.status}")
            self.sleeper(backoff_seconds(attempt, self.base_delay_s, self.max_delay_s, result.headers))
        raise RolloutSamplerError(f"chat completion failed with HTTP {last_status}")


class RolloutSampler:
    """Draw eight seeded completions per prompt and write ``halo-offline-grpo-v1`` JSONL."""

    def __init__(
        self,
        provider: MockRolloutProvider | HttpChatProvider,
        *,
        model: str,
        temperature: float = 0.7,
        top_p: float = 0.95,
        base_seed: int = 0,
        group_size: int = GROUP_SIZE,
    ) -> None:
        if group_size != GROUP_SIZE:
            raise RolloutGroupError(f"group_size must be {GROUP_SIZE}")
        if not isinstance(model, str) or not model.strip():
            raise RolloutSamplerError("model must be a non-empty string")
        if _contains_secret(model):
            raise RolloutSecretError("model contains secret-shaped text")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or float(temperature) < 0:
            raise RolloutSamplerError("temperature must be >= 0")
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 0 < float(top_p) <= 1:
            raise RolloutSamplerError("top_p must be in (0, 1]")
        if isinstance(base_seed, bool) or not isinstance(base_seed, int) or base_seed < 0:
            raise RolloutSamplerError("base_seed must be an integer >= 0")
        self.provider = provider
        self.model = model
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.base_seed = base_seed

    def sample_prompt(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        label: str,
        rewards: Sequence[float],
        prompt_index: int = 0,
        synthetic: bool | None = None,
        dry_run_only: bool | None = None,
    ) -> RolloutGroup:
        prompt, prompt_redactions = _scrub_messages(messages, self._literals())
        if not any(message.get("role") == "user" for message in prompt):
            raise RolloutGroupError("prompt must include a user message")
        if isinstance(prompt_index, bool) or not isinstance(prompt_index, int) or prompt_index < 0:
            raise RolloutSamplerError("prompt_index must be an integer >= 0")
        use_synthetic = isinstance(self.provider, MockRolloutProvider) if synthetic is None else synthetic
        use_dry_run = use_synthetic if dry_run_only is None else dry_run_only
        if use_synthetic != use_dry_run:
            raise RolloutGroupError("synthetic and dry_run_only must both be true or both be false")
        reward_values = _finite_rewards(rewards)
        samples: list[CompletionSample] = []
        redactions = prompt_redactions
        for index in range(GROUP_SIZE):
            seed = completion_seed(self.base_seed, prompt_index, index)
            raw = self.provider.complete(
                messages=prompt,
                model=self.model,
                temperature=self.temperature,
                top_p=self.top_p,
                seed=seed,
                timeout_s=getattr(self.provider, "timeout_s", 30.0),
            )
            sample, found = _sample_from_raw(
                raw,
                index=index,
                seed=seed,
                model=self.model,
                temperature=self.temperature,
                top_p=self.top_p,
                literals=self._literals(),
            )
            redactions += found
            samples.append(sample)
        safe_label, label_hits = scrub_text(label, self._literals())
        if not isinstance(label, str) or not safe_label.strip():
            raise RolloutGroupError("label must be a non-empty string")
        return RolloutGroup(
            label=safe_label,
            prompt=tuple(prompt),
            completions=tuple(samples),
            rewards=reward_values,
            synthetic=use_synthetic,
            dry_run_only=use_dry_run,
            model=self.model,
            temperature=self.temperature,
            top_p=self.top_p,
            redaction_count=redactions + label_hits,
        )

    def export_jsonl(self, groups: Sequence[RolloutGroup], path: str | Path) -> str:
        if not isinstance(groups, Sequence) or isinstance(groups, (str, bytes)) or not groups:
            raise RolloutGroupError("export requires at least one group")
        lines: list[str] = []
        for group in groups:
            if not isinstance(group, RolloutGroup):
                raise RolloutGroupError("export requires RolloutGroup values")
            row = build_offline_row(group)
            line = canonical_json(row)
            if _contains_secret(line) or any(literal in line for literal in self._literals()):
                raise RolloutSecretError("refusing to write secret-shaped text into JSONL")
            parse_group(
                row,
                group_size=GROUP_SIZE,
                require_dry_run=group.synthetic and group.dry_run_only,
            )
            lines.append(line)
        text = "".join(line + "\n" for line in lines)
        Path(path).write_text(text, encoding="utf-8")
        return text

    def _literals(self) -> tuple[str, ...]:
        method = getattr(self.provider, "redaction_literals", None)
        if method is None:
            return ()
        return tuple(method())


def completion_seed(base_seed: int, prompt_index: int, completion_index: int) -> int:
    """Reproducible per-completion seed in ``[0, 2**31)``."""

    if base_seed < 0 or prompt_index < 0 or not 0 <= completion_index < GROUP_SIZE:
        raise RolloutSamplerError("seed schedule indexes are out of range")
    return (base_seed + prompt_index * GROUP_SIZE + completion_index) % _SEED_MODULUS


def backoff_seconds(
    attempt: int,
    base_delay_s: float,
    max_delay_s: float,
    headers: Mapping[str, str],
) -> float:
    """Numeric Retry-After wins. Otherwise ``base * 2**attempt``, then the cap."""

    if attempt < 0:
        raise RolloutSamplerError("attempt must be >= 0")
    requested = _retry_after_seconds(headers)
    if requested is not None:
        return min(max_delay_s, max(0.0, requested))
    return min(max_delay_s, base_delay_s * (2**attempt))


def chat_completions_url(base_url: str) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise RolloutSamplerError("base_url is required")
    trimmed = base_url.strip().rstrip("/")
    if not (trimmed.startswith("https://") or trimmed.startswith("http://")):
        raise RolloutSamplerError("base_url must be http or https")
    if trimmed.endswith("/v1/chat/completions"):
        return trimmed
    if trimmed.endswith("/v1"):
        return trimmed + "/chat/completions"
    return trimmed + "/v1/chat/completions"


def build_offline_row(group: RolloutGroup) -> dict[str, Any]:
    """Row that ``parse_group`` accepts. Sampling metadata sits beside the schema."""

    if not isinstance(group, RolloutGroup):
        raise RolloutGroupError("group must be a RolloutGroup")
    completions: list[list[dict[str, Any]]] = []
    logprobs: list[list[dict[str, Any]]] = []
    seeds: list[int] = []
    for sample in group.completions:
        if not _assistant_visible(sample.message):
            raise RolloutGroupError(f"completions[{sample.index}] has no assistant text or tool call")
        completions.append([dict(sample.message)])
        logprobs.append(
            [{"logprob": item.logprob, "token": item.token} for item in sample.token_logprobs]
        )
        seeds.append(sample.seed)
    row = {
        "completions": completions,
        "dry_run_only": group.dry_run_only,
        "label": group.label,
        "prompt": [dict(message) for message in group.prompt],
        "reward_origin": REWARD_ORIGIN,
        "rewards": list(group.rewards),
        "sampling": {
            "completion_logprobs": logprobs,
            "group_size": GROUP_SIZE,
            "model": group.model,
            "seeds": seeds,
            "temperature": group.temperature,
            "top_p": group.top_p,
        },
        "schema": SCHEMA_NAME,
        "synthetic": group.synthetic,
    }
    try:
        parse_group(row, group_size=GROUP_SIZE, require_dry_run=group.synthetic and group.dry_run_only)
    except OfflineSchemaError as exc:
        raise RolloutGroupError(str(exc)) from exc
    return row


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def scrub_text(value: str, literals: Sequence[str] = ()) -> tuple[str, int]:
    if not isinstance(value, str):
        raise RolloutSamplerError("scrub_text expects a string")
    current = value
    total = 0
    for literal in literals:
        if literal and literal in current:
            pieces = current.split(literal)
            total += len(pieces) - 1
            current = REDACTION.join(pieces)
    for pattern in _SECRET_PATTERNS:
        current, count = pattern.subn(REDACTION, current)
        total += count
    return current, total


def _sample_from_raw(
    raw: RawCompletion,
    *,
    index: int,
    seed: int,
    model: str,
    temperature: float,
    top_p: float,
    literals: Sequence[str],
) -> tuple[CompletionSample, int]:
    if not isinstance(raw, RawCompletion):
        raise RolloutSamplerError("provider returned an unexpected completion")
    content, content_hits = scrub_text(raw.content, literals)
    tool_calls, tool_hits = _scrub_tool_calls(raw.tool_calls, literals)
    logprobs, log_hits = _scrub_logprobs(raw.token_logprobs, literals)
    message: dict[str, Any] = {"content": content, "role": "assistant"}
    if tool_calls:
        message["tool_calls"] = tool_calls
    if not _assistant_visible(message):
        raise RolloutGroupError(f"completions[{index}] has no assistant text or tool call")
    sample = CompletionSample(
        index=index,
        seed=seed,
        message=message,
        temperature=temperature,
        top_p=top_p,
        model=model,
        token_logprobs=tuple(logprobs),
        finish_reason=raw.finish_reason if isinstance(raw.finish_reason, str) else "stop",
    )
    return sample, content_hits + tool_hits + log_hits


def _scrub_messages(
    messages: Sequence[Mapping[str, Any]],
    literals: Sequence[str],
) -> tuple[list[dict[str, Any]], int]:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or not messages:
        raise RolloutGroupError("prompt must be a non-empty message list")
    cleaned: list[dict[str, Any]] = []
    total = 0
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping) or not isinstance(message.get("role"), str):
            raise RolloutGroupError(f"prompt[{index}] must be an object with a role")
        content = message.get("content", "")
        if not isinstance(content, str):
            raise RolloutGroupError(f"prompt[{index}] content must be a string")
        text, found = scrub_text(content, literals)
        total += found
        cleaned.append({"content": text, "role": message["role"]})
    return cleaned, total


def _scrub_tool_calls(
    tool_calls: Sequence[Mapping[str, Any]],
    literals: Sequence[str],
) -> tuple[list[dict[str, Any]], int]:
    cleaned: list[dict[str, Any]] = []
    total = 0
    for call in tool_calls:
        if not isinstance(call, Mapping):
            raise RolloutSamplerError("tool call must be an object")
        scrubbed, found = _scrub_json(dict(call), literals)
        if not isinstance(scrubbed, dict):
            raise RolloutSamplerError("tool call must be an object")
        cleaned.append(scrubbed)
        total += found
    return cleaned, total


def _scrub_logprobs(
    items: Sequence[TokenLogprob],
    literals: Sequence[str],
) -> tuple[list[TokenLogprob], int]:
    cleaned: list[TokenLogprob] = []
    total = 0
    for item in items:
        if not isinstance(item, TokenLogprob):
            raise RolloutSamplerError("token logprob must be a TokenLogprob")
        if isinstance(item.logprob, bool) or not isinstance(item.logprob, (int, float)):
            raise RolloutSamplerError("token logprob must be a finite number")
        number = float(item.logprob)
        if number != number or number in (float("inf"), float("-inf")):
            raise RolloutSamplerError("token logprob must be a finite number")
        token, found = scrub_text(item.token, literals)
        cleaned.append(TokenLogprob(token=token, logprob=number))
        total += found
    return cleaned, total


def _scrub_json(value: Any, literals: Sequence[str]) -> tuple[Any, int]:
    if isinstance(value, str):
        return scrub_text(value, literals)
    if isinstance(value, list):
        items: list[Any] = []
        total = 0
        for item in value:
            scrubbed, found = _scrub_json(item, literals)
            items.append(scrubbed)
            total += found
        return items, total
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        total = 0
        for key, item in value.items():
            if not isinstance(key, str):
                raise RolloutSamplerError("JSON object keys must be strings")
            scrubbed_key, key_hits = scrub_text(key, literals)
            scrubbed, found = _scrub_json(item, literals)
            cleaned[scrubbed_key] = scrubbed
            total += key_hits + found
        return cleaned, total
    if value is None or isinstance(value, (int, float, bool)):
        if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
            raise RolloutSamplerError("JSON numbers must be finite")
        return value, 0
    raise RolloutSamplerError("unsupported JSON value in a tool call")


def _parse_chat_response(body: bytes) -> RawCompletion:
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RolloutSamplerError("chat completion returned non-JSON") from exc
    if not isinstance(payload, dict):
        raise RolloutSamplerError("chat completion JSON must be an object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise RolloutSamplerError("chat completion must return exactly one choice")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise RolloutSamplerError("chat completion choice has no message")
    content = message.get("content")
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise RolloutSamplerError("assistant content must be a string")
    tool_calls = message.get("tool_calls") or []
    if not isinstance(tool_calls, list) or not all(isinstance(call, dict) for call in tool_calls):
        raise RolloutSamplerError("tool_calls must be a list of objects")
    finish = choice.get("finish_reason")
    return RawCompletion(
        content=content,
        tool_calls=tuple(dict(call) for call in tool_calls),
        token_logprobs=tuple(_parse_logprobs(choice.get("logprobs"))),
        finish_reason=finish if isinstance(finish, str) else "stop",
    )


def _parse_logprobs(value: object) -> list[TokenLogprob]:
    if value is None:
        return []
    if not isinstance(value, dict):
        raise RolloutSamplerError("logprobs must be an object")
    content = value.get("content")
    if content is None:
        return []
    if not isinstance(content, list):
        raise RolloutSamplerError("logprobs.content must be a list")
    items: list[TokenLogprob] = []
    for entry in content:
        if not isinstance(entry, dict):
            raise RolloutSamplerError("logprob entry must be an object")
        token = entry.get("token")
        logprob = entry.get("logprob")
        if not isinstance(token, str):
            raise RolloutSamplerError("logprob token must be a string")
        if isinstance(logprob, bool) or not isinstance(logprob, (int, float)):
            raise RolloutSamplerError("logprob must be a finite number")
        number = float(logprob)
        if number != number or number in (float("inf"), float("-inf")):
            raise RolloutSamplerError("logprob must be a finite number")
        items.append(TokenLogprob(token=token, logprob=number))
    return items


def _finite_rewards(rewards: Sequence[float]) -> tuple[float, ...]:
    if not isinstance(rewards, Sequence) or isinstance(rewards, (str, bytes)) or len(rewards) != GROUP_SIZE:
        raise RolloutGroupError(f"rewards must hold {GROUP_SIZE} caller-supplied numbers")
    values: list[float] = []
    for value in rewards:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RolloutGroupError("rewards must be finite numbers")
        number = float(value)
        if number != number or number in (float("inf"), float("-inf")):
            raise RolloutGroupError("rewards must be finite numbers")
        values.append(number)
    return tuple(values)


def _assistant_visible(message: Mapping[str, Any]) -> bool:
    if message.get("role") != "assistant":
        return False
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return True
    tool_calls = message.get("tool_calls")
    return isinstance(tool_calls, list) and bool(tool_calls)


def _contains_secret(value: str) -> bool:
    return any(pattern.search(value) for pattern in _SECRET_PATTERNS)


def _retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    for key, value in headers.items():
        if key.lower() != "retry-after":
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    return None


def _header_map(headers: object) -> dict[str, str]:
    items = getattr(headers, "items", None)
    if items is None:
        return {}
    return {str(key): str(value) for key, value in items()}


def _mock_fingerprint(
    messages: Sequence[Mapping[str, Any]],
    model: str,
    temperature: float,
    top_p: float,
    seed: int,
) -> str:
    payload = {
        "messages": [dict(message) for message in messages],
        "model": model,
        "seed": seed,
        "temperature": temperature,
        "top_p": top_p,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
