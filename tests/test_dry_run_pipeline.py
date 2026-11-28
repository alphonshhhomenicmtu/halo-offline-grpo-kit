"""End-to-end offline dry-run. Network stays closed."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BANNED_WORDS = (
    "delve",
    "tapestry",
    "game-changer",
    "revolutionize",
    "unleash",
    "seamless",
    "elevate",
    "landscape",
    "buckle up",
)
CJK = re.compile(r"[\u3000-\u9fff\uf900-\ufaff\uff00-\uffef]")


def _pipeline():
    path = ROOT / "scripts" / "dry_run_pipeline.py"
    spec = importlib.util.spec_from_file_location("dry_run_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_dry_run_report_is_labeled_and_offline(monkeypatch):
    def explode(*_args, **_kwargs):
        raise AssertionError("dry-run tried to open a network connection")

    monkeypatch.setattr("urllib.request.urlopen", explode)
    report = _pipeline().render_report(ROOT)
    assert report.startswith("offline dry-run only\n")
    assert "Not a training score. Not a benchmark result." in report
    assert "groups: 5" in report
    assert "label=synthetic-tied-group zero_variance=true advantages=[0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000]" in report
    assert "label=synthetic-kl-only-group" in report
    assert "0.0200" in report
    assert "-0.0200" in report
    assert report.count("mock=true") == 5
    assert "we achieved" not in report.lower()
    assert _pipeline().main() == 0


def test_repo_text_stays_in_plain_english():
    product = [ROOT / "README.md", ROOT / "LICENSE", ROOT / "pyproject.toml"]
    product.extend((ROOT / "src").rglob("*.py"))
    product.extend((ROOT / "scripts").rglob("*.py"))
    product.extend((ROOT / "configs").glob("*.yaml"))
    product.append(ROOT / "examples" / "synthetic_trajectories.jsonl")
    code = list(product)
    code.extend((ROOT / "tests").rglob("*.py"))
    for path in code:
        text = path.read_text(encoding="utf-8")
        assert CJK.search(text) is None, path.name
    for path in product:
        lowered = path.read_text(encoding="utf-8").lower()
        for word in BANNED_WORDS:
            assert word not in lowered, f"{path.name} contains {word}"
