"""Model card frontmatter, live-badge refusal, and deterministic rendering."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from halo_grpo.config_schema import load_config
from halo_grpo.hf_card_builder import (
    LIVE_PROVENANCE,
    HardwareMetadata,
    LiveProvenanceError,
    ModelCardBuilder,
    ModelCardError,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_4B = ROOT / "configs" / "qwen3_4b_single_gpu_grpo.yaml"
CONFIG_8B = ROOT / "configs" / "qwen3_8b_rocm_sdpa.yaml"
GIT_SHA = "0123456789abcdef0123456789abcdef01234567"


def _hardware(device_class: str, gpu_name: str) -> HardwareMetadata:
    return HardwareMetadata(
        gpu_name=gpu_name,
        gpu_count=1,
        device_class=device_class,
        vram_gb=96,
        driver="caller-supplied",
        torch_version=None,
    )


def _offline_summary() -> dict[str, object]:
    return {
        "schema": "halo-eval-summary-v1",
        "provenance": "offline-dry-run",
        "mock": False,
        "synthetic": True,
        "dry_run_only": True,
        "network_requests": 0,
        "endpoint": None,
        "api_version": None,
        "run_id": None,
    }


def _live_summary(**overrides: object) -> dict[str, object]:
    summary: dict[str, object] = {
        "schema": "halo-eval-summary-v1",
        "provenance": LIVE_PROVENANCE,
        "mock": False,
        "synthetic": False,
        "dry_run_only": False,
        "network_requests": 2,
        "endpoint": "https://us.whitecircle.com/api/events",
        "api_version": "2026-06-01",
        "run_id": "run_20261128_abc12345",
        "environment_id": "env_demo_001",
        "groups_scored": 1,
        "completions_scored": 8,
    }
    summary.update(overrides)
    return summary


def _builder(
    config_path: Path,
    evaluation: dict[str, object],
    hardware: HardwareMetadata,
) -> ModelCardBuilder:
    config = load_config(config_path)
    return ModelCardBuilder(
        config=config,
        evaluation=evaluation,
        git_sha=GIT_SHA,
        hardware=hardware,
        config_label=config_path.as_posix(),
        evaluation_label="eval-summary.json",
    )


def _frontmatter(card: str) -> dict[str, object]:
    assert card.startswith("---\n")
    end = card.find("\n---\n", 4)
    assert end > 0
    loaded = yaml.safe_load(card[4:end])
    assert isinstance(loaded, dict)
    return loaded


def test_shipped_4b_card_has_valid_frontmatter_and_exact_hyperparams():
    card = _builder(CONFIG_4B, _offline_summary(), _hardware("rtx_pro_6000", "RTX PRO 6000")).render()
    front = _frontmatter(card)
    assert front["license"] == "mit"
    assert front["base_model"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert front["library_name"] == "peft"
    assert front["halo_grader_provenance"] == "offline-dry-run"
    assert front["halo_git_sha"] == GIT_SHA
    assert "whitecircle" in front["tags"]
    assert "grpo" in front["tags"]
    assert "lora" in front["tags"]
    assert "lora_r: 16" in card
    assert "lora_alpha: 32" in card
    assert "lora_dropout: 0.05" in card
    assert "num_generations: 8" in card
    assert "kl_coef: 0.04" in card
    assert "learning_rate: 5.0e-06" in card
    assert "lr_scheduler_type: constant" in card
    assert "q_proj" in card and "down_proj" in card
    assert "flash_attention_2" in card
    assert "scripts/run_grpo_launcher.sh --mode offline-score --backend cuda" in card
    assert "https://<region>.whitecircle.com/api/events" in card
    assert "whitecircle-version: 2026-06-01" in card
    assert "weight * score ** exponent" in card
    assert "No benchmark scores are recorded" in card


def test_rocm_config_selects_the_rocm_command_and_sdpa():
    card = _builder(CONFIG_8B, _offline_summary(), _hardware("rocm", "MI300X")).render()
    front = _frontmatter(card)
    assert front["base_model"] == "Qwen/Qwen3-8B"
    assert "attn_implementation: sdpa" in card
    command = card.split("```bash\n", 1)[1].split("\n```", 1)[0]
    assert command == "scripts/run_grpo_launcher.sh --mode offline-score --backend rocm"
    assert "checklist_item_placeholder" in card
    assert "Do not add `--live-grader`" in card


def test_render_is_deterministic():
    hardware = _hardware("rtx_pro_6000", "RTX PRO 6000")
    first = _builder(CONFIG_4B, _offline_summary(), hardware).render()
    second = _builder(CONFIG_4B, _offline_summary(), hardware).render()
    assert first == second
    assert first.endswith("\n")


def test_offline_card_withholds_the_live_badge():
    card = _builder(CONFIG_4B, _offline_summary(), _hardware("rtx_pro_6000", "RTX PRO 6000")).render()
    front = _frontmatter(card)
    assert front["halo_grader_provenance"] == "offline-dry-run"
    assert "halo_grader_provenance: live-grader" not in card
    assert "live-grader badge: withheld" in card


@pytest.mark.parametrize(
    "overrides",
    [
        {"mock": True},
        {"synthetic": True},
        {"dry_run_only": True},
        {"network_requests": 0},
        {"endpoint": "http://127.0.0.1/api/events"},
        {"api_version": "2020-01-01"},
        {"run_id": "mock"},
        {"run_id": None},
        {"environment_id": "your_environment_id"},
        {"environment_id": None},
    ],
)
def test_live_badge_is_refused_without_real_non_mock_metadata(overrides: dict[str, object]):
    with pytest.raises(LiveProvenanceError, match="refusing live-grader badge"):
        _builder(CONFIG_4B, _live_summary(**overrides), _hardware("rtx_pro_6000", "RTX PRO 6000"))


def test_complete_live_metadata_emits_the_badge_without_inventing_scores():
    card = _builder(CONFIG_4B, _live_summary(), _hardware("rtx_pro_6000", "RTX PRO 6000")).render()
    front = _frontmatter(card)
    assert front["halo_grader_provenance"] == LIVE_PROVENANCE
    assert "live-grader badge: emitted" in card
    assert "https://us.whitecircle.com/api/events" in card
    assert "run_20261128_abc12345" in card
    assert "--live-grader" in card
    assert "WHITE_CIRCLE_API_KEY" in card
    assert "never printed" in card
    assert "No benchmark scores are recorded" in card
    assert "gsm8k" not in card.lower()
    assert "mmlu" not in card.lower()


def test_reported_metrics_are_copied_and_sorted_not_rewritten():
    summary = _offline_summary()
    summary["reported_metrics"] = {"zeta_rate": 0.125, "alpha_count": 3}
    card = _builder(CONFIG_4B, summary, _hardware("rtx_pro_6000", "RTX PRO 6000")).render()
    alpha = card.index("alpha_count: `3`")
    zeta = card.index("zeta_rate: `0.125`")
    assert alpha < zeta
    assert "copied from `reported_metrics`" in card


def test_from_files_matches_in_memory_render(tmp_path: Path):
    evaluation = tmp_path / "summary.json"
    evaluation.write_text(
        '{"schema":"halo-eval-summary-v1","provenance":"offline-dry-run","mock":false,'
        '"synthetic":true,"dry_run_only":true,"network_requests":0}\n',
        encoding="utf-8",
    )
    hardware = _hardware("rtx_pro_6000", "RTX PRO 6000")
    from_file = ModelCardBuilder.from_files(CONFIG_4B, evaluation, GIT_SHA, hardware).render()
    in_memory = _builder(CONFIG_4B, _offline_summary(), hardware).render().replace(
        "eval-summary.json", evaluation.as_posix()
    )
    assert from_file == in_memory


def test_secret_shaped_summary_and_bad_sha_and_device_mismatch_are_rejected(tmp_path: Path):
    leaked = _offline_summary()
    leaked["api_key"] = "not-used"
    with pytest.raises(ModelCardError, match="secret-shaped"):
        _builder(CONFIG_4B, leaked, _hardware("rtx_pro_6000", "RTX PRO 6000"))
    with pytest.raises(ModelCardError, match="git_sha"):
        ModelCardBuilder(
            config=load_config(CONFIG_4B),
            evaluation=_offline_summary(),
            git_sha="HEAD",
            hardware=_hardware("rtx_pro_6000", "RTX PRO 6000"),
            config_label="configs/qwen3_4b_single_gpu_grpo.yaml",
            evaluation_label="eval.json",
        )
    with pytest.raises(ModelCardError, match="device_class"):
        _builder(CONFIG_4B, _offline_summary(), _hardware("rocm", "MI300X"))
    dirty = tmp_path / "summary.json"
    dirty.write_text('{"authorization": "bearer secret"}\n', encoding="utf-8")
    with pytest.raises(ModelCardError, match="secret-shaped text"):
        ModelCardBuilder.from_files(
            CONFIG_4B, dirty, GIT_SHA, _hardware("rtx_pro_6000", "RTX PRO 6000")
        )


def test_mock_provenance_stays_mock_and_rejects_network_requests():
    summary = _offline_summary()
    summary["provenance"] = "mock-grader"
    summary["mock"] = True
    summary["synthetic"] = True
    card = _builder(CONFIG_4B, summary, _hardware("rtx_pro_6000", "RTX PRO 6000")).render()
    assert _frontmatter(card)["halo_grader_provenance"] == "mock-grader"
    assert "live-grader badge: withheld" in card
    summary["network_requests"] = 1
    with pytest.raises(ModelCardError, match="mock-grader"):
        _builder(CONFIG_4B, summary, _hardware("rtx_pro_6000", "RTX PRO 6000"))
