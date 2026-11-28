"""Validation tests for the turnkey Day-1 multi-track GRPO & ablation config."""

from pathlib import Path
import yaml


def test_day1_multitrack_config_valid() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg_path = root / "configs" / "day1_multitrack_ablation.yaml"
    assert cfg_path.exists()
    raw = cfg_path.read_text(encoding="utf-8")
    # Ensure zero leaked secrets
    for bad in ("sk-", "hf_", "ghp_", "API_KEY="):
        assert bad not in raw
    cfg = yaml.safe_load(raw)
    assert cfg["schema"] == "halo-day1-ablation-v1"
    assert cfg["hardware"]["attn_implementation"] == "sdpa"
    assert cfg["hardware"]["flash_attn_allowed"] is False
    assert cfg["grpo"]["kl_coef"] == 0.04
    assert len(cfg["target_tracks"]) == 3
    assert len(cfg["ablation_arms"]) == 4
    assert cfg["dataset"]["total_prompts"] == 384
