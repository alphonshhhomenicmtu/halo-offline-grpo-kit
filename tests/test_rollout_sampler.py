"""Eight-completion groups, backoff, invalid groups, and JSONL export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from halo_grpo.offline_grpo import COMPLETIONS_PER_GROUP, load_offline_jsonl
from halo_grpo.rollout_sampler import (
    GROUP_SIZE,
    CompletionSample,
    HttpChatProvider,
    HttpResult,
    MockRolloutProvider,
    RolloutGroup,
    RolloutGroupError,
    RolloutSampler,
    RolloutSamplerError,
    TokenLogprob,
    completion_seed,
)

MODEL = "Qwen/Qwen3-8B"
PROMPT = [{"role": "user", "content": "Reply with one short offline sentence."}]
REWARDS = [1, 0, 1, 0, 1, 0, 1, 0]


class ScriptedTransport:
    """In-memory HTTP script. It never opens a socket."""

    def __init__(self, steps: list[tuple[int, dict[str, str], dict | None]]) -> None:
        self.steps = list(steps)
        self.seen: list[dict] = []

    def post(self, url: str, headers: dict[str, str], body: bytes, timeout_s: float) -> HttpResult:
        self.seen.append(
            {
                "url": url,
                "headers": dict(headers),
                "body": json.loads(body.decode("utf-8")),
                "timeout_s": timeout_s,
            }
        )
        status, response_headers, payload = self.steps.pop(0)
        raw = b"" if payload is None else json.dumps(payload).encode("utf-8")
        return HttpResult(status, raw, response_headers)


def _ok_payload(text: str, logprob: float = -0.2) -> dict:
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "logprobs": {"content": [{"token": text, "logprob": logprob}]},
                "message": {"role": "assistant", "content": text},
            }
        ]
    }


def _sampler(provider: MockRolloutProvider | None = None, **kwargs) -> RolloutSampler:
    return RolloutSampler(
        provider or MockRolloutProvider(),
        model=kwargs.pop("model", MODEL),
        temperature=kwargs.pop("temperature", 0.7),
        top_p=kwargs.pop("top_p", 0.95),
        base_seed=kwargs.pop("base_seed", 100),
        **kwargs,
    )


def test_group_has_eight_completions_and_a_stable_seed_schedule():
    provider = MockRolloutProvider()
    sampler = _sampler(provider)
    first = sampler.sample_prompt(PROMPT, label="prompt-a", rewards=REWARDS, prompt_index=0)
    second = sampler.sample_prompt(PROMPT, label="prompt-b", rewards=REWARDS, prompt_index=1)
    again = _sampler().sample_prompt(PROMPT, label="prompt-a", rewards=REWARDS, prompt_index=0)

    assert GROUP_SIZE == COMPLETIONS_PER_GROUP == 8
    assert len(first.completions) == 8
    assert [sample.index for sample in first.completions] == list(range(8))
    assert [sample.seed for sample in first.completions] == [completion_seed(100, 0, index) for index in range(8)]
    assert [sample.seed for sample in second.completions] == list(range(108, 116))
    assert [call["seed"] for call in provider.calls] == list(range(100, 116))
    assert [sample.message["content"] for sample in first.completions] == [
        sample.message["content"] for sample in again.completions
    ]
    assert len({sample.message["content"] for sample in first.completions}) == 8
    assert first.temperature == 0.7
    assert first.top_p == 0.95
    assert all(sample.token_logprobs for sample in first.completions)
    assert first.completions[0].token_logprobs[0].logprob == -0.01
    assert first.synthetic is True and first.dry_run_only is True


def test_retry_backoff_on_429_500_and_503(monkeypatch: pytest.MonkeyPatch):
    def forbid_network(*_args, **_kwargs):
        raise AssertionError("live network call")

    monkeypatch.setattr("urllib.request.urlopen", forbid_network)
    delays: list[float] = []
    transport = ScriptedTransport(
        [
            (429, {"Retry-After": "0.5"}, {"error": "slow down"}),
            (500, {}, {"error": "unavailable"}),
            (503, {}, {"error": "busy"}),
            (200, {}, _ok_payload("scripted-ok", -0.25)),
        ]
    )
    provider = HttpChatProvider(
        "http://127.0.0.1:8000",
        transport,
        api_key="local-test-key",
        sleeper=delays.append,
        max_retries=4,
        base_delay_s=0.25,
        max_delay_s=8.0,
    )
    raw = provider.complete(
        messages=PROMPT,
        model=MODEL,
        temperature=0.7,
        top_p=0.95,
        seed=100,
    )
    assert raw.content == "scripted-ok"
    assert raw.token_logprobs == (TokenLogprob("scripted-ok", -0.25),)
    assert delays == [0.5, 0.5, 1.0]
    assert transport.seen[0]["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    body = transport.seen[0]["body"]
    assert body["n"] == 1
    assert body["seed"] == 100
    assert body["logprobs"] is True
    assert body["temperature"] == 0.7
    assert body["top_p"] == 0.95
    assert transport.seen[0]["headers"]["Authorization"] == "Bearer local-test-key"
    assert "local-test-key" not in repr(provider)


def test_non_retryable_status_does_not_sleep():
    delays: list[float] = []
    transport = ScriptedTransport([(400, {}, {"error": "bad request"})])
    provider = HttpChatProvider("https://example.test/v1", transport, sleeper=delays.append, max_retries=3)
    with pytest.raises(RolloutSamplerError, match="HTTP 400"):
        provider.complete(messages=PROMPT, model=MODEL, temperature=0.7, top_p=0.95, seed=1)
    assert delays == []
    assert len(transport.seen) == 1


def test_exhausted_retries_hide_the_api_key():
    key = "sk-proj-abcdef1234567890"
    delays: list[float] = []
    transport = ScriptedTransport(
        [
            (429, {}, {"error": key}),
            (503, {}, {"error": f"Bearer {key}"}),
        ]
    )
    provider = HttpChatProvider(
        "http://127.0.0.1:8000/v1/chat/completions",
        transport,
        api_key=key,
        sleeper=delays.append,
        max_retries=1,
        base_delay_s=0.25,
        max_delay_s=8.0,
    )
    with pytest.raises(RolloutSamplerError, match="HTTP 503") as caught:
        provider.complete(messages=PROMPT, model=MODEL, temperature=0.7, top_p=0.95, seed=3)
    assert delays == [0.25]
    assert key not in str(caught.value)
    assert "Bearer" not in str(caught.value)


def test_invalid_groups_are_rejected():
    with pytest.raises(RolloutGroupError, match="group_size must be 8"):
        _sampler(group_size=4)

    sampler = _sampler()
    with pytest.raises(RolloutGroupError, match="8"):
        sampler.sample_prompt(PROMPT, label="short-rewards", rewards=[1, 0, 1], prompt_index=0)
    with pytest.raises(RolloutGroupError, match="user message"):
        sampler.sample_prompt([{"role": "system", "content": "only a system turn"}], label="no-user", rewards=REWARDS)
    with pytest.raises(RolloutGroupError, match="synthetic and dry_run_only"):
        sampler.sample_prompt(PROMPT, label="flags", rewards=REWARDS, synthetic=True, dry_run_only=False)

    class BlankProvider(MockRolloutProvider):
        def complete(self, **kwargs):
            del kwargs
            from halo_grpo.rollout_sampler import RawCompletion

            return RawCompletion(content="  ", tool_calls=(), token_logprobs=(), finish_reason="stop")

    with pytest.raises(RolloutGroupError, match="no assistant text or tool call"):
        RolloutSampler(BlankProvider(), model=MODEL).sample_prompt(PROMPT, label="blank", rewards=REWARDS)

    lone = CompletionSample(
        index=0,
        seed=1,
        message={"role": "assistant", "content": "only one"},
        temperature=0.7,
        top_p=0.95,
        model=MODEL,
        token_logprobs=(),
        finish_reason="stop",
    )
    with pytest.raises(RolloutGroupError, match="8"):
        RolloutGroup(
            label="partial",
            prompt=tuple(PROMPT),
            completions=(lone,),
            rewards=tuple(float(value) for value in REWARDS),
            synthetic=True,
            dry_run_only=True,
            model=MODEL,
            temperature=0.7,
            top_p=0.95,
            redaction_count=0,
        )


def test_round_trip_jsonl_matches_offline_loader(tmp_path: Path):
    sampler = _sampler()
    group = sampler.sample_prompt(PROMPT, label="prompt-a", rewards=REWARDS, prompt_index=0)
    path = tmp_path / "rollouts.jsonl"
    text = sampler.export_jsonl([group], path)
    loaded = load_offline_jsonl(path, require_dry_run=True)

    assert loaded[0].schema_name == "halo-offline-grpo-v1"
    assert loaded[0].label == "prompt-a"
    assert loaded[0].synthetic is True and loaded[0].dry_run_only is True
    assert len(loaded[0].completions) == 8
    assert [message["content"] for message in loaded[0].prompt] == [PROMPT[0]["content"]]
    assert loaded[0].rewards == tuple(float(value) for value in REWARDS)
    assert [completion[0]["content"] for completion in loaded[0].completions] == [
        sample.message["content"] for sample in group.completions
    ]

    row = json.loads(text.splitlines()[0])
    assert row["reward_origin"] == "caller-supplied"
    assert row["sampling"]["model"] == MODEL
    assert row["sampling"]["temperature"] == 0.7
    assert row["sampling"]["top_p"] == 0.95
    assert row["sampling"]["group_size"] == 8
    assert row["sampling"]["seeds"] == list(range(100, 108))
    assert len(row["sampling"]["completion_logprobs"]) == 8
    assert row["sampling"]["completion_logprobs"][3][0]["token"] == group.completions[3].message["content"]
    assert path.read_text(encoding="utf-8") == text
    assert text.endswith("\n")


def test_secrets_are_scrubbed_before_request_and_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def forbid_network(*_args, **_kwargs):
        raise AssertionError("live network call")

    monkeypatch.setattr("urllib.request.urlopen", forbid_network)
    secret = "sk-proj-abcdef1234567890"
    leaked = "prefix sk-live-abcdef1234567890 suffix"
    transport = ScriptedTransport([(200, {}, _ok_payload(leaked)) for _ in range(8)])
    provider = HttpChatProvider(
        "http://127.0.0.1:8000",
        transport,
        api_key=secret,
        sleeper=lambda _delay: None,
        max_retries=0,
    )
    sampler = RolloutSampler(provider, model=MODEL, base_seed=7, temperature=0.7, top_p=0.95)
    group = sampler.sample_prompt(
        [{"role": "user", "content": f"do not keep {secret}"}],
        label="secret-prompt",
        rewards=[0, 0, 0, 0, 0, 0, 0, 0],
        synthetic=True,
        dry_run_only=True,
    )
    text = sampler.export_jsonl([group], tmp_path / "secret.jsonl")
    loaded = load_offline_jsonl(tmp_path / "secret.jsonl", require_dry_run=True)

    assert secret not in text
    assert "sk-live-abcdef1234567890" not in text
    assert "[REDACTED]" in text
    assert group.redaction_count >= 1
    request_bodies = json.dumps([item["body"] for item in transport.seen])
    assert secret not in request_bodies
    assert loaded[0].completions[0][0]["content"] == "prefix [REDACTED] suffix"
    assert "Bearer" not in text
