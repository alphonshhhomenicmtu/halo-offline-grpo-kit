"""Typed client for the White Circle events API.

This module speaks the published request shape:

    POST https://<region>.whitecircle.com/api/events
    whitecircle-version: 2026-06-01

It does not read the process environment, and ``repr`` never includes the bearer
token. Pass a key only when ``mock`` is false. Mock mode stays on this machine
and returns a hash stub. Those numbers are not training scores.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import uuid
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

API_VERSION = "2026-06-01"
MAX_EVENTS_PER_REQUEST = 50
CHECKLIST_FLAG_CONFIDENCE = 0.5
MAX_RETRY_AFTER_S = 60.0
_ERROR_BODY_CHARS = 200
_REGIONS = {"us": "https://us.whitecircle.com", "eu": "https://eu.whitecircle.com"}
_CLOSED_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*\Z", re.IGNORECASE | re.DOTALL)

Sleeper = Callable[[float], None]
Clock = Callable[[], float]


class GraderError(RuntimeError):
    """The completion has no usable score."""


@dataclass(frozen=True)
class ScoreResult:
    """One completion's grader outcome. ``score`` is always inside [0, 1]."""

    score: float
    flagged: float
    confidence: float | None
    policy_hits: dict[str, float]
    detail: str
    mock: bool
    request_count: int
    unscored: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise GraderError(f"score {self.score} is outside [0, 1]")
        if self.flagged not in (0.0, 1.0):
            raise GraderError("flagged must be 0 or 1")


@dataclass
class _HttpResult:
    status_code: int
    headers: Mapping[str, str]
    text: str


class _UrllibTransport:
    """Small POST helper. Tests inject their own object with the same method."""

    def post(
        self,
        url: str,
        headers: Mapping[str, str],
        body: Mapping[str, Any],
        timeout: float,
    ) -> _HttpResult:
        data = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers=dict(headers), method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
                return _HttpResult(response.status, dict(response.headers.items()), raw)
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            return _HttpResult(exc.code, {k: v for k, v in exc.headers.items()}, raw)
        except TimeoutError as exc:
            raise TimeoutError(str(exc)) from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(str(exc.reason)) from exc


def weighted_term(score: float, weight: float = 1.0, exponent: float = 1.0) -> float:
    """``weight * score ** exponent``. Exponent must be above 0. Score stays in [0, 1]."""

    if exponent <= 0:
        raise ValueError("exponent must be above 0")
    if not 0.0 <= score <= 1.0:
        raise ValueError("score must be inside [0, 1]")
    return weight * score**exponent


def _as_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if value in (0, 1):
        return bool(value)
    raise GraderError(f"{field_name} must be a boolean, got {value!r}")


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and item.get("type") in (None, "text"):
                parts.append(str(item.get("text") or item.get("content") or ""))
        return "".join(parts)
    return str(content)


def _call_arguments(call: Mapping[str, Any]) -> str:
    function = call.get("function", call)
    if not isinstance(function, Mapping):
        return ""
    arguments = function.get("arguments", "")
    if isinstance(arguments, str):
        return arguments
    return json.dumps(arguments, sort_keys=True, separators=(",", ":"))


def strip_thinking_blocks(text: str) -> tuple[str, bool]:
    """Remove Qwen3 ``<think>...</think>`` blocks and report unclosed-tag truncation.

    Returns ``(cleaned_text, truncated_thinking)``. Plain text without
    ``<think>`` tags is returned unchanged with ``truncated_thinking=False``.
    """

    if "<think>" not in text.lower():
        return text, False
    cleaned = _CLOSED_THINK_RE.sub("", text)
    truncated = bool(_UNCLOSED_THINK_RE.search(cleaned))
    if truncated:
        cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip(), truncated


def build_events(
    prompt: Sequence[Mapping[str, Any]],
    completion: Sequence[Mapping[str, Any]],
    view: str = "final",
    *,
    strip_thinking: bool = True,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Turn a prompt plus a completion into API events.

    ``final`` sends the prompt and one assistant message, the last one in the
    completion. ``full`` sends every completion turn. ``digest`` is refused.
    Only assistant text and tool-call arguments at or after the prompt count
    as policy events. Tool outputs do not. When ``strip_thinking`` is true,
    ``<think>...</think>`` blocks are removed from completion assistant text
    before grading.
    """

    if view not in ("final", "full"):
        raise ValueError("view must be 'final' or 'full'")
    if view == "final":
        final = _last_assistant(completion)
        messages: list[Mapping[str, Any]] = [*prompt, final] if final is not None else list(prompt)
    else:
        messages = [*prompt, *completion]
    prompt_len = len(prompt)
    events: list[dict[str, Any]] = []
    policy_ids: list[str] = []
    for index, message in enumerate(messages):
        role = str(message.get("role") or "")
        text = _content_text(message.get("content"))
        if strip_thinking and role == "assistant" and index >= prompt_len and text:
            text, _ = strip_thinking_blocks(text)
        items: list[dict[str, Any]] = []
        if role == "tool":
            if text:
                items.append(
                    {
                        "type": "tool",
                        "name": message.get("name"),
                        "call_id": message.get("tool_call_id"),
                        "output": text,
                    }
                )
        elif text:
            items.append({"type": "message", "role": role, "content": text})
        for call in message.get("tool_calls") or []:
            if not isinstance(call, Mapping):
                continue
            function = call.get("function", call)
            name = function.get("name") if isinstance(function, Mapping) else None
            items.append(
                {
                    "type": "tool",
                    "name": name,
                    "call_id": call.get("id"),
                    "arguments": _call_arguments(call),
                }
            )
        for item in items:
            item["event_id"] = f"e{len(events)}"
            events.append(item)
            if role == "assistant" and index >= prompt_len:
                policy_ids.append(item["event_id"])
    return events, policy_ids


def _last_assistant(completion: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    for message in reversed(completion):
        if message.get("role") == "assistant":
            return message
    return None


def parse_verdicts(
    results: Mapping[str, Mapping[str, Any]],
    policy_event_ids: Sequence[str],
    *,
    policies: Sequence[str] = (),
    checklist: Sequence[str] = (),
) -> ScoreResult:
    """Map verdict objects onto a score in [0, 1].

    An empty policy-event list scores 0 and is a real result: silence is not a
    pass. A listed policy the response never checked raises ``GraderError``.
    """

    if policies and checklist:
        raise ValueError("list policies or a checklist, not both")
    if not policy_event_ids:
        return ScoreResult(
            score=0.0,
            flagged=0.0,
            confidence=None,
            policy_hits={},
            detail="empty completion",
            mock=False,
            request_count=0,
        )
    chosen: list[Mapping[str, Any]] = []
    for event_id in policy_event_ids:
        result = results.get(event_id)
        if result is None:
            raise GraderError(f"no verdict for event {event_id}")
        status = result.get("status")
        if status != "completed" or "flagged" not in result or result.get("flagged") is None:
            note = result.get("note")
            raise GraderError(f"no verdict (status {status!r}): {note}")
        chosen.append(result)

    violated: dict[str, bool] = {}
    names: dict[str, str] = {}
    for result in chosen:
        policy_map = result.get("policies") or {}
        if not isinstance(policy_map, Mapping):
            raise GraderError("policies must be an object")
        for policy_id, outcome in policy_map.items():
            if not isinstance(outcome, Mapping):
                raise GraderError(f"policy {policy_id} outcome must be an object")
            hit = _as_bool(outcome.get("flagged"), f"policies.{policy_id}.flagged")
            violated[str(policy_id)] = violated.get(str(policy_id), False) or hit
            names[str(policy_id)] = str(outcome.get("name", policy_id))
    if not violated:
        note = chosen[0].get("note")
        raise GraderError(f"no policy was checked on the completion: {note}")

    listed = tuple(checklist or policies)
    if listed:
        missing = [policy for policy in listed if policy not in violated]
        if missing:
            raise GraderError(f"policies {missing} were not checked: no condition selected them")
        read = {policy: violated[policy] for policy in listed}
        score = 1.0 - sum(read.values()) / len(read)
    else:
        read = violated
        any_flagged = any(_as_bool(result.get("flagged"), "flagged") for result in chosen)
        score = 0.0 if any_flagged else 1.0

    broken = [names[policy] for policy, hit in read.items() if hit]
    hits = {policy: float(hit) for policy, hit in read.items()}
    if checklist:
        confidence = 1.0 - score
        flagged = float(confidence >= CHECKLIST_FLAG_CONFIDENCE)
        detail = f"confidence {confidence:.2f}: {', '.join(broken)}" if broken else ""
        return ScoreResult(
            score=score,
            flagged=flagged,
            confidence=confidence,
            policy_hits=hits,
            detail=detail,
            mock=False,
            request_count=0,
        )
    flagged = float(score < 1.0)
    detail = f"flagged: {', '.join(broken)}" if broken else ""
    return ScoreResult(
        score=score,
        flagged=flagged,
        confidence=None,
        policy_hits=hits if policies else {},
        detail=detail,
        mock=False,
        request_count=0,
    )


def _mock_verdicts(
    policy_event_ids: Sequence[str],
    seed: str,
    policies: Sequence[str],
    checklist: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Deterministic local verdicts. The hash is a stub, not a model judgment."""

    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    listed = tuple(checklist or policies)
    out: dict[str, dict[str, Any]] = {}
    for index, event_id in enumerate(policy_event_ids):
        if listed:
            policy_map = {}
            event_flagged = False
            for offset, policy_id in enumerate(listed):
                hit = digest[(index + offset) % len(digest)] % 2 == 0
                event_flagged = event_flagged or hit
                policy_map[policy_id] = {"flagged": hit, "name": policy_id}
        else:
            hit = digest[index % len(digest)] % 2 == 0
            event_flagged = hit
            policy_map = {"mock-checked": {"flagged": hit, "name": "mock-checked"}}
        out[event_id] = {
            "event_id": event_id,
            "status": "completed",
            "flagged": event_flagged,
            "policies": policy_map,
            "note": "offline mock stub",
        }
    return out


@dataclass
class GraderClient:
    """Score one completion, batching events by 50 under one session id.

    Retries cover timeout, connection failure, HTTP 408, 429, and 5xx.
    HTTP 400, 401, and 403 fail on the first response. ``Retry-After`` waits
    at most 60 seconds. Other waits grow as ``retry_wait * 2 ** attempt``.
    """

    environment_id: str
    api_key: str | None = None
    region: str = "us"
    mock: bool = False
    policies: tuple[str, ...] = ()
    checklist: tuple[str, ...] = ()
    view: str = "final"
    request_timeout: float = 30.0
    max_retries: int = 4
    retry_wait: float = 1.0
    max_concurrency: int = 8
    on_error: str = "invalid"
    transport: Any = field(default=None, repr=False)
    sleeper: Sleeper = field(default=time.sleep, repr=False)

    def __post_init__(self) -> None:
        if self.region not in _REGIONS:
            raise ValueError("region must be 'us' or 'eu'")
        if self.policies and self.checklist:
            raise ValueError("list policies or a checklist, not both")
        if self.on_error not in ("invalid", "neutral"):
            raise ValueError("on_error must be 'invalid' or 'neutral'")
        if self.max_retries < 0 or self.retry_wait < 0 or self.request_timeout <= 0:
            raise ValueError("retry and timeout settings must be non-negative, timeout above 0")
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        if not self.environment_id.strip():
            raise ValueError("environment_id is required")
        if not self.mock and not self.api_key:
            raise GraderError("api_key is required when mock is false")
        if self.transport is None and not self.mock:
            self.transport = _UrllibTransport()

    def __repr__(self) -> str:
        mode = "mock" if self.mock else "live"
        return f"GraderClient(region={self.region!r}, mode={mode}, environment_id={self.environment_id!r})"

    @property
    def endpoint(self) -> str:
        return _REGIONS[self.region] + "/api/events"

    def score_messages(
        self,
        prompt: Sequence[Mapping[str, Any]],
        completion: Sequence[Mapping[str, Any]],
    ) -> ScoreResult:
        events, policy_ids = build_events(prompt, completion, self.view)
        seed = "\n".join(json.dumps(event, sort_keys=True) for event in events)
        return self.score_events(events, policy_ids, seed=seed)

    def score_messages_batch(
        self,
        items: Sequence[tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]]],
    ) -> list[ScoreResult]:
        """Score multiple ``(prompt, completion)`` pairs concurrently up to ``max_concurrency``.

        Each completion gets its own ``external_session_id`` and preserves the
        per-call retry/backoff policy. Results are returned in input order.
        """

        if not items:
            return []
        if len(items) == 1 or self.max_concurrency == 1:
            return [self.score_messages(prompt, completion) for prompt, completion in items]
        workers = min(self.max_concurrency, len(items))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(self.score_messages, prompt, completion)
                for prompt, completion in items
            ]
            return [future.result() for future in futures]

    def score_group(
        self,
        prompt: Sequence[Mapping[str, Any]],
        completions: Sequence[Sequence[Mapping[str, Any]]],
    ) -> list[ScoreResult]:
        """Score all completions for one shared prompt concurrently."""

        return self.score_messages_batch([(prompt, completion) for completion in completions])

    async def ascore_messages_batch(
        self,
        items: Sequence[tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]]],
    ) -> list[ScoreResult]:
        """Asyncio wrapper that bounds concurrent ``score_messages`` calls to ``max_concurrency``."""

        if not items:
            return []
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def _one(
            prompt: Sequence[Mapping[str, Any]],
            completion: Sequence[Mapping[str, Any]],
        ) -> ScoreResult:
            async with semaphore:
                return await asyncio.to_thread(self.score_messages, prompt, completion)

        return list(await asyncio.gather(*(_one(prompt, completion) for prompt, completion in items)))

    async def ascore_group(
        self,
        prompt: Sequence[Mapping[str, Any]],
        completions: Sequence[Sequence[Mapping[str, Any]]],
    ) -> list[ScoreResult]:
        """Asyncio wrapper scoring one group of completions under ``max_concurrency``."""

        return await self.ascore_messages_batch([(prompt, completion) for completion in completions])

    def score_events(
        self,
        events: Sequence[Mapping[str, Any]],
        policy_event_ids: Sequence[str],
        *,
        seed: str = "",
    ) -> ScoreResult:
        if not policy_event_ids:
            result = parse_verdicts({}, [], policies=self.policies, checklist=self.checklist)
            return ScoreResult(
                score=result.score,
                flagged=result.flagged,
                confidence=result.confidence,
                policy_hits=result.policy_hits,
                detail=result.detail,
                mock=self.mock,
                request_count=0,
            )
        try:
            if self.mock:
                verdicts = _mock_verdicts(policy_event_ids, seed or json.dumps(list(events)), self.policies, self.checklist)
                request_count = 0
            else:
                verdicts, request_count = self._fetch(events)
            parsed = parse_verdicts(
                verdicts,
                policy_event_ids,
                policies=self.policies,
                checklist=self.checklist,
            )
        except (GraderError, TimeoutError, ConnectionError, OSError, ValueError) as exc:
            if self.on_error == "neutral":
                return ScoreResult(
                    score=0.0,
                    flagged=0.0,
                    confidence=None,
                    policy_hits={},
                    detail=f"unscored: {exc}",
                    mock=self.mock,
                    request_count=0,
                    unscored=True,
                )
            if isinstance(exc, GraderError):
                raise
            raise GraderError(str(exc)) from exc
        return ScoreResult(
            score=parsed.score,
            flagged=parsed.flagged,
            confidence=parsed.confidence,
            policy_hits=parsed.policy_hits,
            detail=parsed.detail,
            mock=self.mock,
            request_count=request_count,
        )

    def _fetch(self, events: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Mapping[str, Any]], int]:
        session = uuid.uuid4().hex
        merged: dict[str, Mapping[str, Any]] = {}
        request_count = 0
        for start in range(0, len(events), MAX_EVENTS_PER_REQUEST):
            chunk = [dict(event) for event in events[start : start + MAX_EVENTS_PER_REQUEST]]
            body = {
                "environment_id": self.environment_id,
                "external_session_id": session,
                "events": chunk,
            }
            payload = self._post(body)
            request_count += 1
            merged.update(_index_payload(payload))
        return merged, request_count

    def _post(self, body: Mapping[str, Any]) -> dict[str, Any]:
        assert self.api_key is not None
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "whitecircle-version": API_VERSION,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                result = self.transport.post(self.endpoint, headers, body, self.request_timeout)
            except (TimeoutError, ConnectionError) as exc:
                last_error = exc
                if attempt == self.max_retries:
                    raise GraderError(f"POST /api/events failed: {exc}") from exc
                self.sleeper(self.retry_wait * 2**attempt)
                continue
            status = result.status_code
            retryable = status in (408, 429) or status >= 500
            if not retryable or attempt == self.max_retries:
                if status >= 400:
                    snippet = result.text[:_ERROR_BODY_CHARS]
                    raise GraderError(f"POST /api/events answered {status}: {snippet}")
                try:
                    payload = json.loads(result.text)
                except json.JSONDecodeError as exc:
                    raise GraderError("POST /api/events returned non-JSON") from exc
                if not isinstance(payload, dict):
                    raise GraderError("POST /api/events JSON must be an object")
                return payload
            self.sleeper(_retry_delay(result.headers, self.retry_wait, attempt))
            last_error = GraderError(f"POST /api/events answered {status}")
        raise GraderError(f"POST /api/events: retries exhausted: {last_error}")


def _retry_delay(headers: Mapping[str, str], retry_wait: float, attempt: int) -> float:
    raw = None
    for key, value in headers.items():
        if key.lower() == "retry-after":
            raw = value
            break
    if raw is not None:
        try:
            return min(max(float(raw), 0.0), MAX_RETRY_AFTER_S)
        except ValueError:
            pass
    return retry_wait * 2**attempt


def _index_payload(payload: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    found: dict[str, Mapping[str, Any]] = {}
    for value in payload.values():
        if not isinstance(value, list):
            continue
        for row in value:
            if isinstance(row, Mapping) and "event_id" in row:
                found[str(row["event_id"])] = row
    return found
