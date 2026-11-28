"""End-to-end offline drill. No network, no downloaded weights, no live badge."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from halo_grpo.dataset_builder import CATEGORIES
from halo_grpo.hf_card_builder import HardwareMetadata, LiveProvenanceError, ModelCardBuilder
from halo_grpo.offline_grpo import COMPLETIONS_PER_GROUP, load_offline_jsonl

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_full_offline_drill.py"
CONFIG = ROOT / "configs" / "qwen3_4b_single_gpu_grpo.yaml"


def _drill():
    spec = importlib.util.spec_from_file_location("run_full_offline_drill", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tree_sha(directory: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    assert files
    for path in files:
        digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _frontmatter(card: str) -> dict:
    assert card.startswith("---\n")
    end = card.find("\n---\n", 4)
    assert end > 0
    loaded = yaml.safe_load(card[4:end])
    assert isinstance(loaded, dict)
    return loaded


def test_drill_writes_valid_offline_outputs(tmp_path):
    module = _drill()
    out = tmp_path / "drill"
    result = module.run_drill(out, 42)
    assert result["mock"] is True
    assert result["synthetic"] is True
    assert result["dry_run_only"] is True
    assert result["network_requests"] == 0

    summary = json.loads((out / "eval-summary.json").read_text(encoding="utf-8"))
    assert summary["schema"] == "halo-eval-summary-v1"
    assert summary["provenance"] == "mock-grader"
    assert summary["mock"] is True
    assert summary["synthetic"] is True
    assert summary["dry_run_only"] is True
    assert summary["network_requests"] == 0
    assert summary["measured_benchmark"] is False
    assert summary["groups_scored"] == len(CATEGORIES) * (4 + 2)
    assert summary["completions_scored"] == summary["groups_scored"] * COMPLETIONS_PER_GROUP
    metrics = summary["reported_metrics"]
    assert set(metrics) >= {"mock_mean_group_score", "mock_pass_at_1", "paired_mean_delta_mock_minus_placeholder"}
    assert all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in metrics.values())

    readme = (out / "README.md").read_text(encoding="utf-8")
    front = _frontmatter(readme)
    assert front["halo_grader_provenance"] == "mock-grader"
    assert front["license"] == "mit"
    assert front["base_model"] == "Qwen/Qwen3-4B-Instruct-2507"
    hyper = readme.split("```yaml\n", 1)[1].split("\n```", 1)[0]
    loaded_hyper = yaml.safe_load(hyper)
    assert loaded_hyper["lora_r"] == 16
    assert loaded_hyper["num_generations"] == 8
    assert "live-grader badge: withheld" in readme
    assert "live-grader badge: emitted" not in readme
    assert "Not a live /api/events run and not a model benchmark." in readme or "mock: `true`" in readme

    for name in ("dataset/offline_grpo_train.jsonl", "dataset/offline_grpo_val.jsonl", "scored/train.jsonl", "scored/val.jsonl"):
        rows = [
            json.loads(line)
            for line in (out / name).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert rows
        counts: dict[str, int] = {}
        for row in rows:
            assert row["synthetic"] is True
            assert row["dry_run_only"] is True
            counts[row["category"]] = counts.get(row["category"], 0) + 1
        assert set(counts) == set(CATEGORIES)
        expected = 4 if name.endswith("train.jsonl") else 2
        assert all(value == expected for value in counts.values())

    reloaded = load_offline_jsonl(out / "scored" / "train.jsonl", require_dry_run=True)
    assert len(reloaded) == len(CATEGORIES) * 4
    assert all(len(group.rewards) == COMPLETIONS_PER_GROUP for group in reloaded)
    assert all(0.0 <= value <= 1.0 for group in reloaded for value in group.rewards)
    manifest = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["dry_run_only"] is True
    assert manifest["mock"] is True
    assert "eval-summary.json" in manifest["files"]
    assert "README.md" in manifest["files"]


def test_drill_refuses_to_emit_a_live_badge(tmp_path):
    module = _drill()
    out = tmp_path / "refused"
    with pytest.raises(module.DrillError, match="refusing live-grader badge"):
        module.run_drill(out, 42, live=True)
    assert not (out / "README.md").exists()
    assert not (out / "eval-summary.json").exists()

    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--out-dir", str(tmp_path / "cli"), "--seed", "42", "--live"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "refusing live-grader badge" in proc.stderr
    assert not (tmp_path / "cli" / "README.md").exists()

    ok = module.run_drill(tmp_path / "ok", 42)
    summary = json.loads(Path(ok["eval_summary"]).read_text(encoding="utf-8"))
    summary["provenance"] = "live-grader"
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    with pytest.raises(LiveProvenanceError, match="refusing live-grader badge"):
        ModelCardBuilder(
            config=config,
            evaluation=summary,
            git_sha="0123456789abcdef",
            hardware=HardwareMetadata(gpu_name="unprobed", gpu_count=1, device_class="rtx_pro_6000"),
            config_label="configs/qwen3_4b_single_gpu_grpo.yaml",
            evaluation_label="eval-summary.json",
        )


def test_two_runs_share_one_tree_sha256(tmp_path):
    module = _drill()
    left = tmp_path / "left"
    right = tmp_path / "right"
    module.run_drill(left, 42)
    module.run_drill(right, 42)
    assert _tree_sha(left) == _tree_sha(right)
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--out-dir", str(tmp_path / "cli"), "--seed", "42"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "offline dry-run complete" in proc.stdout
    assert "dry_run_only=true" in proc.stdout
    assert _tree_sha(tmp_path / "cli") == _tree_sha(left)
