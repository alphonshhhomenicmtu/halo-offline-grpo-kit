"""Launcher contract. The script is executed. It does not install wheels or print keys."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_grpo_launcher.sh"
CJK = re.compile(r"[\u3000-\u9fff\uf900-\ufaff\uff00-\uffef]")
SECRET = "wc-secret-do-not-print"


def _run(args: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged = os.environ.copy()
    merged.pop("WHITE_CIRCLE_API_KEY", None)
    merged.pop("ROCM_PATH", None)
    if env:
        merged.update(env)
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        cwd=ROOT,
        env=merged,
        text=True,
        capture_output=True,
        check=False,
    )


def _plan(stdout: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key in {
            "mode",
            "backend",
            "config",
            "attn",
            "checkpoint",
            "live_grader",
            "cuda_torch_wheels",
            "flash_attn_install",
        }:
            found[key] = value
    return found


def test_bash_syntax_is_clean():
    probe = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert probe.returncode == 0, probe.stderr
    text = SCRIPT.read_text(encoding="utf-8")
    assert CJK.search(text) is None
    assert text.startswith("#!/usr/bin/env bash")
    assert os.access(SCRIPT, os.X_OK)


def test_default_is_dry_run_and_hides_a_set_key():
    result = _run([], env={"WHITE_CIRCLE_API_KEY": SECRET})
    assert result.returncode == 0, result.stderr
    plan = _plan(result.stdout)
    assert plan["mode"] == "dry-run"
    assert plan["live_grader"] == "off"
    assert SECRET not in result.stdout
    assert SECRET not in result.stderr
    assert "pip install" not in result.stdout


def test_cuda_backend_selects_blackwell_config_and_local_checkpoints():
    result = _run(["--backend", "cuda", "--dry-run"])
    assert result.returncode == 0, result.stderr
    plan = _plan(result.stdout)
    assert plan["backend"] == "cuda"
    assert plan["config"] == "configs/qwen3_4b_single_gpu_grpo.yaml"
    assert plan["attn"] == "flash_attention_2"
    assert plan["checkpoint"] == "./runs/halo-grpo"
    assert plan["flash_attn_install"] == "not-installed"


def test_rocm_backend_selects_sdpa_and_refuses_cuda_wheels():
    result = _run(["--backend", "rocm", "--mode", "prep-rocm"])
    assert result.returncode == 0, result.stderr
    plan = _plan(result.stdout)
    assert plan["backend"] == "rocm"
    assert plan["config"] == "configs/qwen3_8b_rocm_sdpa.yaml"
    assert plan["attn"] == "sdpa"
    assert plan["checkpoint"] == "/mnt/workspace/halo-grpo"
    assert plan["cuda_torch_wheels"] == "refused"
    assert plan["flash_attn_install"] == "refused"
    assert "pip install" not in result.stdout
    assert "pip install" not in result.stderr


def test_train_blackwell_on_rocm_refuses_the_overwrite():
    result = _run(["--backend", "rocm", "--mode", "train-blackwell"])
    assert result.returncode == 4
    blob = result.stdout + result.stderr
    assert "overwrite ROCm torch with CUDA wheels" in blob
    assert "install flash-attn on ROCm" in blob
    assert "mode=train-blackwell" not in result.stdout


def test_live_grader_requires_the_key_and_never_prints_it():
    missing = _run(["--live-grader"])
    assert missing.returncode == 2
    assert "WHITE_CIRCLE_API_KEY is required" in missing.stderr
    assert SECRET not in missing.stdout
    assert SECRET not in missing.stderr

    present = _run(["--backend", "cuda", "--live-grader"], env={"WHITE_CIRCLE_API_KEY": SECRET})
    assert present.returncode == 0, present.stderr
    assert _plan(present.stdout)["live_grader"] == "on"
    assert SECRET not in present.stdout
    assert SECRET not in present.stderr


def test_offline_score_stays_local():
    result = _run(["--backend", "cuda", "--mode", "offline-score"])
    assert result.returncode == 0, result.stderr
    assert "offline dry-run only" in result.stdout
    assert "mock=true" in result.stdout
    assert _plan(result.stdout)["config"] == "configs/qwen3_4b_single_gpu_grpo.yaml"
