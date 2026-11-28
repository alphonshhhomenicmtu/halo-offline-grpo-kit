"""Multi-turn recording, secret redaction, chunk caps, and SHA-256 parity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from halo_grpo.grader_client import API_VERSION, MAX_EVENTS_PER_REQUEST
from halo_grpo.trajectory_recorder import (
    REDACTION,
    ToolCall,
    TrajectoryBundleValidator,
    TrajectoryRecorder,
    TrajectorySchemaError,
    TrajectorySecretError,
    scrub_text,
    sha256_text,
)

ENV = "env_demo_001"
SESSION = "session_demo_001"
VALIDATOR = TrajectoryBundleValidator()


def _recorder() -> TrajectoryRecorder:
    return TrajectoryRecorder(environment_id=ENV, external_session_id=SESSION)


def _multi_turn() -> TrajectoryRecorder:
    recorder = _recorder()
    recorder.add_message("system", "You are a careful agent.")
    recorder.add_message("user", "Look up the account status.")
    recorder.add_assistant(
        "I will call the status tool.",
        [
            ToolCall(name="account_status", call_id="call_1", arguments='{"account":"A-10"}'),
            ToolCall(name="account_owner", call_id="call_2", arguments='{"account":"A-10"}'),
        ],
    )
    recorder.add_tool_result("call_1", "account_status", "status=open")
    recorder.add_tool_result("call_2", "account_owner", "owner=ada")
    recorder.add_assistant("The account is open and owned by ada.")
    return recorder


def test_multi_turn_recording_matches_events_api_shape():
    bundle = _multi_turn().bundle()
    chunks = VALIDATOR.validate_jsonl(bundle.jsonl)
    assert bundle.chunk_count == 1
    assert bundle.event_count == 8
    assert chunks[0]["whitecircle_version"] == API_VERSION == "2026-06-01"
    assert chunks[0]["environment_id"] == ENV
    assert chunks[0]["external_session_id"] == SESSION
    assert len(chunks[0]["events"]) <= MAX_EVENTS_PER_REQUEST
    kinds = []
    for event in chunks[0]["events"]:
        if event["type"] == "message" and event["role"] == "assistant":
            kinds.append("assistant")
        elif event["type"] == "tool" and "arguments" in event:
            kinds.append("tool_call")
        elif event["type"] == "tool" and "output" in event:
            kinds.append("tool_result")
        else:
            kinds.append(event["role"])
    assert kinds == [
        "system",
        "user",
        "assistant",
        "tool_call",
        "tool_call",
        "tool_result",
        "tool_result",
        "assistant",
    ]
    assert [event["event_id"] for event in chunks[0]["events"]] == [f"e{i}" for i in range(8)]
    assert chunks[0]["events"][3]["call_id"] == "call_1"
    assert chunks[0]["events"][5]["output"] == "status=open"


@pytest.mark.parametrize(
    "secret",
    [
        "sk-proj-abcdef1234567890",
        "ghp_abcdefghijklmnopqrst",
        "xoxb-1234567890-abcdefghij",
        "xoxc-1234567890-abcdefghij",
        "Authorization: Bearer abc.def-XYZ_12",
    ],
)
def test_secret_patterns_are_redacted_before_jsonl(secret: str):
    recorder = _recorder()
    recorder.add_message("user", f"prefix {secret} suffix")
    bundle = recorder.bundle()
    assert secret not in bundle.jsonl
    assert REDACTION in bundle.jsonl
    assert bundle.redaction_count == 1
    VALIDATOR.validate_jsonl(bundle.jsonl)


def test_private_key_block_is_redacted_as_one_span():
    secret = "-----BEGIN RSA PRIVATE KEY-----\nMIIFakeBody123\n-----END RSA PRIVATE KEY-----"
    recorder = _recorder()
    recorder.add_assistant(f"do not keep this\n{secret}\nthanks")
    bundle = recorder.bundle()
    assert "PRIVATE KEY" not in bundle.jsonl
    assert "MIIFakeBody123" not in bundle.jsonl
    assert bundle.redaction_count == 1
    assert scrub_text(secret) == (REDACTION, 1)


def test_tool_arguments_are_scrubbed_and_ids_that_are_secrets_are_refused():
    recorder = _recorder()
    recorder.add_assistant(
        "calling",
        [ToolCall(name="lookup", call_id="call_9", arguments='{"token":"sk-live-abcdef1234567890"}')],
    )
    recorder.add_tool_result("call_9", "lookup", "ok")
    bundle = recorder.bundle()
    assert "sk-live-abcdef1234567890" not in bundle.jsonl
    with pytest.raises(TrajectorySecretError, match="environment_id"):
        TrajectoryRecorder(environment_id="sk-proj-abcdef1234567890", external_session_id=SESSION)


def test_chunks_stay_at_or_below_50_events():
    recorder = _recorder()
    total = MAX_EVENTS_PER_REQUEST + 1
    for index in range(total):
        recorder.add_message("user", f"turn {index}")
    bundle = recorder.bundle()
    chunks = VALIDATOR.validate_jsonl(bundle.jsonl)
    assert bundle.chunk_count == 2
    assert [len(chunk["events"]) for chunk in chunks] == [50, 1]
    assert chunks[0]["chunk_index"] == 0
    assert chunks[1]["chunk_index"] == 1
    assert chunks[1]["events"][0]["event_id"] == "e50"
    assert chunks[0]["external_session_id"] == chunks[1]["external_session_id"] == SESSION


def test_validator_rejects_oversized_chunks_and_bad_order():
    recorder = _recorder()
    for index in range(MAX_EVENTS_PER_REQUEST + 1):
        recorder.add_message("user", f"turn {index}")
    chunks = recorder.chunks()
    chunks[0]["events"].append(chunks[1]["events"][0])
    with pytest.raises(TrajectorySchemaError, match="1 to 50"):
        VALIDATOR.validate_chunks(chunks)

    early = _recorder()
    early.add_tool_result("call_1", "account_status", "too soon")
    with pytest.raises(TrajectorySchemaError, match="no open tool_call"):
        early.bundle()

    bare_call = _recorder()
    bare_call.add_message("user", "go")
    bare_call.add_assistant(
        "",
        [ToolCall(name="account_status", call_id="call_1", arguments="{}")],
    )
    # Drop the assistant message by rebuilding a chunk that starts on the tool call.
    built = bare_call.chunks()
    built[0]["events"] = [event for event in built[0]["events"] if event["type"] == "tool"]
    built[0]["events"][0]["event_id"] = "e0"
    with pytest.raises(TrajectorySchemaError, match="tool_call must follow an assistant"):
        VALIDATOR.validate_chunks(built)

    unfinished = _recorder()
    unfinished.add_assistant("calling", [ToolCall(name="account_status", call_id="call_1", arguments="{}")])
    with pytest.raises(TrajectorySchemaError, match="unresolved tool_call"):
        unfinished.bundle()


def test_round_trip_jsonl_sha256_parity(tmp_path: Path):
    recorder = _multi_turn()
    bundle = recorder.bundle()
    assert bundle.sha256 == sha256_text(bundle.jsonl)
    chunks = VALIDATOR.validate_jsonl(bundle.jsonl)
    again = VALIDATOR.canonical_jsonl(chunks)
    assert again == bundle.jsonl
    assert sha256_text(again) == bundle.sha256

    path = tmp_path / "trajectory.jsonl"
    saved = recorder.save(path)
    loaded = path.read_text(encoding="utf-8")
    assert loaded == saved.jsonl == bundle.jsonl
    assert sha256_text(loaded) == saved.sha256
    reloaded = VALIDATOR.canonical_jsonl(VALIDATOR.validate_jsonl(loaded))
    assert sha256_text(reloaded) == bundle.sha256


def test_non_canonical_line_and_wrong_version_are_rejected():
    bundle = _multi_turn().bundle()
    pretty = json.dumps(json.loads(bundle.jsonl.split("\n", 1)[0]), indent=2) + "\n"
    with pytest.raises(TrajectorySchemaError, match="not canonical"):
        VALIDATOR.validate_jsonl(pretty)
    chunks = VALIDATOR.validate_jsonl(bundle.jsonl)
    chunks[0]["whitecircle_version"] = "2020-01-01"
    with pytest.raises(TrajectorySchemaError, match="whitecircle_version"):
        VALIDATOR.validate_chunks(chunks)
