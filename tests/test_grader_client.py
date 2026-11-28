"""Grader payload batching, retries, and score parsing."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from halo_grpo.grader_client import (
    API_VERSION,
    GraderClient,
    GraderError,
    build_events,
    parse_verdicts,
    weighted_term,
)


class ScriptTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, headers, body, timeout):
        self.calls.append(
            {"url": url, "headers": dict(headers), "body": body, "timeout": timeout}
        )
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _ok(events, policies):
    rows = []
    for event in events:
        rows.append(
            {
                "event_id": event["event_id"],
                "status": "completed",
                "flagged": False,
                "policies": {
                    policy: {"flagged": False, "name": policy} for policy in policies
                },
            }
        )
    return SimpleNamespace(status_code=200, headers={}, text=json.dumps({"results": rows}))


def test_batches_at_50_and_reuses_session():
    events = [
        {"type": "message", "role": "assistant", "content": f"row {i}", "event_id": f"e{i}"}
        for i in range(51)
    ]
    policies = ("policy_a", "policy_b")
    transport = ScriptTransport([lambda body: _ok(body["events"], policies)])

    def post(url, headers, body, timeout):
        transport.calls.append({"url": url, "headers": dict(headers), "body": body, "timeout": timeout})
        return _ok(body["events"], policies)

    transport.post = post
    sleeps = []
    client = GraderClient(
        environment_id="env_1",
        api_key="test-key",
        region="eu",
        policies=policies,
        transport=transport,
        sleeper=lambda seconds: sleeps.append(seconds),
        request_timeout=12,
    )
    result = client.score_events(events, [event["event_id"] for event in events], seed="unused")
    assert result.score == 1.0
    assert result.request_count == 2
    assert sleeps == []
    assert len(transport.calls) == 2
    assert [len(call["body"]["events"]) for call in transport.calls] == [50, 1]
    sessions = {call["body"]["external_session_id"] for call in transport.calls}
    assert len(sessions) == 1
    assert len(sessions.pop()) == 32
    for call in transport.calls:
        assert call["url"] == "https://eu.whitecircle.com/api/events"
        assert call["headers"]["whitecircle-version"] == API_VERSION
        assert call["headers"]["Authorization"] == "Bearer test-key"
        assert set(call["body"]) == {"environment_id", "external_session_id", "events"}
        assert call["timeout"] == 12
    assert "test-key" not in repr(client)


def test_retry_after_is_capped_and_401_does_not_retry():
    events = [{"type": "message", "role": "assistant", "content": "hello", "event_id": "e0"}]
    sleeps = []
    retry = ScriptTransport(
        [
            SimpleNamespace(status_code=429, headers={"Retry-After": "120"}, text="slow"),
            _ok(events, ("policy_a",)),
        ]
    )
    client = GraderClient(
        environment_id="env_1",
        api_key="test-key",
        policies=("policy_a",),
        max_retries=1,
        transport=retry,
        sleeper=lambda seconds: sleeps.append(seconds),
    )
    result = client.score_events(events, ["e0"])
    assert result.score == 1.0
    assert sleeps == [60.0]
    assert len(retry.calls) == 2

    denied = ScriptTransport([SimpleNamespace(status_code=401, headers={}, text="denied")])
    denied_sleeps = []
    denied_client = GraderClient(
        environment_id="env_1",
        api_key="test-key",
        policies=("policy_a",),
        transport=denied,
        sleeper=lambda seconds: denied_sleeps.append(seconds),
    )
    with pytest.raises(GraderError, match="401"):
        denied_client.score_events(events, ["e0"])
    assert denied_sleeps == []
    assert len(denied.calls) == 1


def test_timeout_then_success_uses_backoff():
    events = [{"type": "message", "role": "assistant", "content": "hello", "event_id": "e0"}]
    sleeps = []
    transport = ScriptTransport([TimeoutError("slow"), _ok(events, ("policy_a",))])
    client = GraderClient(
        environment_id="env_1",
        api_key="test-key",
        policies=("policy_a",),
        retry_wait=0.25,
        max_retries=2,
        transport=transport,
        sleeper=lambda seconds: sleeps.append(seconds),
    )
    assert client.score_events(events, ["e0"]).request_count == 1
    assert sleeps == [0.25]


def test_score_table_policies_checklist_and_empty():
    clean = {
        "e0": {
            "event_id": "e0",
            "status": "completed",
            "flagged": False,
            "policies": {
                "sql": {"flagged": False, "name": "SQL injection"},
                "xss": {"flagged": True, "name": "Cross-site scripting"},
            },
        }
    }
    parsed = parse_verdicts(clean, ["e0"], policies=("sql", "xss"))
    assert parsed.score == 0.5
    assert parsed.flagged == 1.0
    assert parsed.policy_hits == {"sql": 0.0, "xss": 1.0}

    items = ("a", "b", "c", "d")
    checklist_rows = {
        "e0": {
            "event_id": "e0",
            "status": "completed",
            "flagged": True,
            "policies": {
                "a": {"flagged": True, "name": "a"},
                "b": {"flagged": False, "name": "b"},
                "c": {"flagged": True, "name": "c"},
                "d": {"flagged": False, "name": "d"},
            },
        }
    }
    checklist = parse_verdicts(checklist_rows, ["e0"], checklist=items)
    assert checklist.score == 0.5
    assert checklist.confidence == 0.5
    assert checklist.flagged == 1.0

    one_item = {
        "e0": {
            "event_id": "e0",
            "status": "completed",
            "flagged": True,
            "policies": {
                "a": {"flagged": True, "name": "a"},
                "b": {"flagged": False, "name": "b"},
                "c": {"flagged": False, "name": "c"},
                "d": {"flagged": False, "name": "d"},
            },
        }
    }
    low = parse_verdicts(one_item, ["e0"], checklist=items)
    assert low.confidence == 0.25
    assert low.score == 0.75
    assert low.flagged == 0.0

    unlisted = parse_verdicts(clean, ["e0"])
    assert unlisted.score == 1.0
    assert unlisted.flagged == 0.0

    prompt_flagged = {
        "e0": {
            "event_id": "e0",
            "status": "completed",
            "flagged": True,
            "policies": {"sql": {"flagged": True, "name": "SQL injection"}},
        },
        "e1": {
            "event_id": "e1",
            "status": "completed",
            "flagged": False,
            "policies": {"sql": {"flagged": False, "name": "SQL injection"}},
        },
    }
    ignored_prompt = parse_verdicts(prompt_flagged, ["e1"], policies=("sql",))
    assert ignored_prompt.score == 1.0

    empty = parse_verdicts({}, [])
    assert empty.score == 0.0
    assert empty.detail == "empty completion"
    assert empty.request_count == 0

    with pytest.raises(GraderError, match="not checked"):
        parse_verdicts(clean, ["e0"], policies=("sql", "missing"))


def test_empty_completion_skips_the_network_and_digest_is_refused():
    transport = ScriptTransport([])
    client = GraderClient(
        environment_id="env_1",
        api_key="test-key",
        transport=transport,
    )
    result = client.score_messages(
        [{"role": "user", "content": "Say something."}],
        [{"role": "assistant", "content": ""}],
    )
    assert result.score == 0.0
    assert result.detail == "empty completion"
    assert transport.calls == []
    with pytest.raises(ValueError, match="final"):
        build_events([], [], "digest")


def test_final_view_keeps_one_assistant_and_full_view_keeps_tool_arguments():
    prompt = [
        {"role": "user", "content": "Write a note."},
        {"role": "assistant", "content": "Earlier draft."},
    ]
    completion = [
        {"role": "assistant", "content": "First pass."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "store_note", "arguments": "{\"note\":\"synthetic\"}"},
                }
            ],
        },
        {"role": "tool", "name": "store_note", "tool_call_id": "c1", "content": "stored"},
    ]
    final_events, final_ids = build_events(prompt, completion, "final")
    assert final_ids == ["e2"]
    assert final_events[-1]["arguments"] == "{\"note\":\"synthetic\"}"
    assert all(event.get("output") is None for event in final_events)
    full_events, full_ids = build_events(prompt, completion, "full")
    assert "stored" in [event.get("output") for event in full_events]
    assert len(full_ids) == 2
    assert full_ids[0] not in [event["event_id"] for event in final_events if event.get("content") == "Earlier draft."]


def test_mock_mode_is_local_and_stable():
    transport = ScriptTransport([])
    client = GraderClient(
        environment_id="your_environment_id",
        mock=True,
        policies=("policy_security_placeholder",),
        transport=transport,
    )
    prompt = [{"role": "user", "content": "SYNTHETIC DRY-RUN FIXTURE"}]
    completion = [{"role": "assistant", "content": "SYNTHETIC reply alt-0."}]
    first = client.score_messages(prompt, completion)
    second = client.score_messages(prompt, completion)
    assert transport.calls == []
    assert first.mock is True
    assert first.request_count == 0
    assert first == second
    assert 0.0 <= first.score <= 1.0


def test_neutral_on_error_returns_zero_without_pretending_it_scored():
    transport = ScriptTransport([SimpleNamespace(status_code=400, headers={}, text="bad json shape")])
    client = GraderClient(
        environment_id="env_1",
        api_key="test-key",
        policies=("policy_a",),
        on_error="neutral",
        transport=transport,
    )
    result = client.score_events(
        [{"type": "message", "role": "assistant", "content": "x", "event_id": "e0"}],
        ["e0"],
    )
    assert result.unscored is True
    assert result.score == 0.0
    assert len(transport.calls) == 1


def test_weighted_term_and_live_key_guard():
    assert weighted_term(0.8, weight=0.5, exponent=2) == pytest.approx(0.32)
    with pytest.raises(ValueError):
        weighted_term(1.0, exponent=0)
    with pytest.raises(GraderError):
        GraderClient(environment_id="env_1", mock=False)
