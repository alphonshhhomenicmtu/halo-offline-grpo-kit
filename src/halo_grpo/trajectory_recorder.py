"""Record multi-turn trajectories as White Circle ``/api/events`` JSONL.

Chunks follow the published request body: ``whitecircle-version`` 2026-06-01,
``environment_id``, ``external_session_id``, and at most 50 events. Strings are
scrubbed before any JSONL is built. This module does not read the environment
and does not upload.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from halo_grpo.grader_client import API_VERSION, MAX_EVENTS_PER_REQUEST

BUNDLE_SCHEMA = "halo-trajectory-bundle-v1"
REDACTION = "[REDACTED]"
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_EVENT_ID = re.compile(r"^e(\d+)$")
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


class TrajectorySchemaError(ValueError):
    """The bundle is not a canonical White Circle event trajectory."""


class TrajectorySecretError(TrajectorySchemaError):
    """A secret-shaped string was still present, or an id itself was a secret."""


@dataclass(frozen=True)
class ToolCall:
    """One assistant tool call. ``arguments`` is the raw argument string."""

    name: str
    call_id: str
    arguments: str


@dataclass(frozen=True)
class TrajectoryBundle:
    """Canonical JSONL plus the SHA-256 of those exact UTF-8 bytes."""

    jsonl: str
    sha256: str
    event_count: int
    chunk_count: int
    redaction_count: int
    external_session_id: str
    environment_id: str


@dataclass
class TrajectoryRecorder:
    """Append turns, scrub secrets, then emit chunked JSONL."""

    environment_id: str
    external_session_id: str

    def __post_init__(self) -> None:
        _require_safe_id(self.environment_id, "environment_id")
        _require_safe_id(self.external_session_id, "external_session_id")
        self._events: list[dict[str, Any]] = []
        self._redactions = 0

    def add_message(self, role: str, content: str) -> None:
        if role not in ("system", "user", "assistant"):
            raise TrajectorySchemaError("add_message role must be system, user, or assistant")
        if not isinstance(content, str):
            raise TrajectorySchemaError("content must be a string")
        self._push_message(role, content)

    def add_assistant(self, content: str, tool_calls: Sequence[ToolCall] = ()) -> None:
        if not isinstance(content, str):
            raise TrajectorySchemaError("content must be a string")
        self._push_message("assistant", content)
        for call in tool_calls:
            self._push_tool_call(call)

    def add_tool_result(self, call_id: str, name: str, output: str) -> None:
        if not isinstance(output, str):
            raise TrajectorySchemaError("tool output must be a string")
        event = {
            "type": "tool",
            "name": name,
            "call_id": call_id,
            "output": output,
        }
        self._append(event)

    def chunks(self) -> list[dict[str, Any]]:
        if not self._events:
            raise TrajectorySchemaError("trajectory has no events")
        chunks: list[dict[str, Any]] = []
        for index, start in enumerate(range(0, len(self._events), MAX_EVENTS_PER_REQUEST)):
            chunk_events = self._events[start : start + MAX_EVENTS_PER_REQUEST]
            chunks.append(
                {
                    "chunk_index": index,
                    "environment_id": self.environment_id,
                    "events": chunk_events,
                    "external_session_id": self.external_session_id,
                    "whitecircle_version": API_VERSION,
                }
            )
        return chunks

    def to_jsonl(self) -> str:
        lines = [_canonical(chunk) for chunk in self.chunks()]
        return "".join(line + "\n" for line in lines)

    def bundle(self) -> TrajectoryBundle:
        jsonl = self.to_jsonl()
        TrajectoryBundleValidator().validate_jsonl(jsonl)
        return TrajectoryBundle(
            jsonl=jsonl,
            sha256=sha256_text(jsonl),
            event_count=len(self._events),
            chunk_count=(len(self._events) + MAX_EVENTS_PER_REQUEST - 1) // MAX_EVENTS_PER_REQUEST,
            redaction_count=self._redactions,
            external_session_id=self.external_session_id,
            environment_id=self.environment_id,
        )

    def save(self, path: str | Path) -> TrajectoryBundle:
        bundle = self.bundle()
        Path(path).write_text(bundle.jsonl, encoding="utf-8")
        return bundle

    def _push_message(self, role: str, content: str) -> None:
        self._append({"type": "message", "role": role, "content": content})

    def _push_tool_call(self, call: ToolCall) -> None:
        if not isinstance(call, ToolCall):
            raise TrajectorySchemaError("tool_calls must be ToolCall values")
        self._append(
            {
                "type": "tool",
                "name": call.name,
                "call_id": call.call_id,
                "arguments": call.arguments,
            }
        )

    def _append(self, event: dict[str, Any]) -> None:
        scrubbed, count = _scrub_event(event)
        self._redactions += count
        scrubbed["event_id"] = f"e{len(self._events)}"
        self._events.append(scrubbed)


class TrajectoryBundleValidator:
    """Check required fields, assistant/tool order, and the 50-event chunk cap."""

    def validate_jsonl(self, jsonl: str) -> list[dict[str, Any]]:
        if not jsonl.endswith("\n") or "\r" in jsonl:
            raise TrajectorySchemaError("JSONL must use \\n line endings and end with a newline")
        lines = jsonl.split("\n")[:-1]
        if not lines:
            raise TrajectorySchemaError("JSONL is empty")
        chunks: list[dict[str, Any]] = []
        for line in lines:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TrajectorySchemaError("JSONL line is not canonical") from exc
            if not isinstance(payload, dict) or line != _canonical(payload):
                raise TrajectorySchemaError("JSONL line is not canonical")
            chunks.append(payload)
        self.validate_chunks(chunks)
        return chunks

    def validate_chunks(self, chunks: Sequence[Mapping[str, Any]]) -> None:
        if not isinstance(chunks, Sequence) or isinstance(chunks, (str, bytes)) or not chunks:
            raise TrajectorySchemaError("chunks must be a non-empty list")
        session = ""
        environment = ""
        expected_event = 0
        open_calls: dict[str, str] = {}
        seen_assistant = False
        previous_was_call_run = False
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, Mapping):
                raise TrajectorySchemaError(f"chunk {index} must be an object")
            if chunk.get("chunk_index") != index:
                raise TrajectorySchemaError(f"chunk_index must be {index}")
            if chunk.get("whitecircle_version") != API_VERSION:
                raise TrajectorySchemaError(f"whitecircle_version must be {API_VERSION}")
            environment_id = chunk.get("environment_id")
            session_id = chunk.get("external_session_id")
            _require_safe_id(environment_id, "environment_id")
            _require_safe_id(session_id, "external_session_id")
            if index == 0:
                environment = str(environment_id)
                session = str(session_id)
            elif environment_id != environment or session_id != session:
                raise TrajectorySchemaError("every chunk must share environment_id and external_session_id")
            events = chunk.get("events")
            if not isinstance(events, list) or not events or len(events) > MAX_EVENTS_PER_REQUEST:
                raise TrajectorySchemaError(
                    f"chunk {index} must contain 1 to {MAX_EVENTS_PER_REQUEST} events"
                )
            extra = set(chunk) - {
                "chunk_index",
                "environment_id",
                "events",
                "external_session_id",
                "whitecircle_version",
            }
            if extra:
                raise TrajectorySchemaError(f"chunk {index} has unknown fields {sorted(extra)}")
            for event in events:
                kind = _validate_event(event, expected_event)
                _reject_secrets(event)
                if kind == "assistant":
                    seen_assistant = True
                    previous_was_call_run = False
                elif kind == "tool_call":
                    if not seen_assistant or (not previous_was_call_run and _previous_kind(chunks, expected_event) != "assistant"):
                        raise TrajectorySchemaError("tool_call must follow an assistant event")
                    call_id = str(event["call_id"])
                    if call_id in open_calls:
                        raise TrajectorySchemaError(f"duplicate tool_call {call_id}")
                    open_calls[call_id] = str(event["name"])
                    previous_was_call_run = True
                elif kind == "tool_result":
                    call_id = str(event["call_id"])
                    if call_id not in open_calls:
                        raise TrajectorySchemaError(f"tool_result {call_id} has no open tool_call")
                    if event.get("name") != open_calls[call_id]:
                        raise TrajectorySchemaError(f"tool_result name does not match tool_call {call_id}")
                    del open_calls[call_id]
                    previous_was_call_run = False
                else:
                    previous_was_call_run = False
                expected_event += 1
        if open_calls:
            raise TrajectorySchemaError(f"unresolved tool_call ids: {sorted(open_calls)}")

    def canonical_jsonl(self, chunks: Sequence[Mapping[str, Any]]) -> str:
        self.validate_chunks(chunks)
        return "".join(_canonical(dict(chunk)) + "\n" for chunk in chunks)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def scrub_text(value: str) -> tuple[str, int]:
    """Replace secret-shaped spans. The replacement count is the number of spans."""

    if not isinstance(value, str):
        raise TrajectorySchemaError("scrub_text expects a string")
    total = 0
    current = value
    for pattern in _SECRET_PATTERNS:
        current, count = pattern.subn(REDACTION, current)
        total += count
    return current, total


def _canonical(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _scrub_event(event: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    count = 0
    cleaned: dict[str, Any] = {}
    for key, value in event.items():
        if not isinstance(value, str):
            raise TrajectorySchemaError(f"{key} must be a string")
        scrubbed, found = scrub_text(value)
        cleaned[key] = scrubbed
        count += found
    return cleaned, count


def _validate_event(event: object, expected_index: int) -> str:
    if not isinstance(event, Mapping):
        raise TrajectorySchemaError("event must be an object")
    event_id = event.get("event_id")
    if not isinstance(event_id, str):
        raise TrajectorySchemaError("event_id is required")
    match = _EVENT_ID.fullmatch(event_id)
    if match is None or int(match.group(1)) != expected_index:
        raise TrajectorySchemaError(f"event_id must be e{expected_index}")
    kind = event.get("type")
    if kind == "message":
        role = event.get("role")
        if role not in ("system", "user", "assistant"):
            raise TrajectorySchemaError("message role must be system, user, or assistant")
        if not isinstance(event.get("content"), str):
            raise TrajectorySchemaError("message content must be a string")
        if set(event) != {"type", "role", "content", "event_id"}:
            raise TrajectorySchemaError("message event has unexpected fields")
        return "assistant" if role == "assistant" else "message"
    if kind == "tool":
        name = event.get("name")
        call_id = event.get("call_id")
        if not isinstance(name, str) or not name.strip():
            raise TrajectorySchemaError("tool name is required")
        if not isinstance(call_id, str) or not call_id.strip():
            raise TrajectorySchemaError("tool call_id is required")
        has_args = "arguments" in event
        has_output = "output" in event
        if has_args == has_output:
            raise TrajectorySchemaError("tool event must be a tool_call or a tool_result")
        if has_args:
            if not isinstance(event.get("arguments"), str):
                raise TrajectorySchemaError("tool_call arguments must be a string")
            if set(event) != {"type", "name", "call_id", "arguments", "event_id"}:
                raise TrajectorySchemaError("tool_call has unexpected fields")
            return "tool_call"
        if not isinstance(event.get("output"), str):
            raise TrajectorySchemaError("tool_result output must be a string")
        if set(event) != {"type", "name", "call_id", "output", "event_id"}:
            raise TrajectorySchemaError("tool_result has unexpected fields")
        return "tool_result"
    raise TrajectorySchemaError("event type must be message or tool")


def _previous_kind(chunks: Sequence[Mapping[str, Any]], event_index: int) -> str | None:
    if event_index == 0:
        return None
    flat: list[Mapping[str, Any]] = []
    for chunk in chunks:
        events = chunk.get("events")
        if isinstance(events, list):
            flat.extend(event for event in events if isinstance(event, Mapping))
    previous = flat[event_index - 1]
    return _kind_of(previous)


def _kind_of(event: Mapping[str, Any]) -> str:
    if event.get("type") == "message" and event.get("role") == "assistant":
        return "assistant"
    if event.get("type") == "tool" and "arguments" in event:
        return "tool_call"
    if event.get("type") == "tool" and "output" in event:
        return "tool_result"
    return "message"


def _reject_secrets(event: Mapping[str, Any]) -> None:
    for key, value in event.items():
        if isinstance(value, str) and _contains_secret(value):
            raise TrajectorySecretError(f"secret-shaped text in {key}")


def _contains_secret(value: str) -> bool:
    return any(pattern.search(value) for pattern in _SECRET_PATTERNS)


def _require_safe_id(value: object, name: str) -> None:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise TrajectorySchemaError(f"{name} must be a short safe identifier")
    if _contains_secret(value):
        raise TrajectorySecretError(f"{name} contains secret-shaped text")
