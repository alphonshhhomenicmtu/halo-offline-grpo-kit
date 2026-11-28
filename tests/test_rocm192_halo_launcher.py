"""Offline tests for the ModelScope AMD MI300X 192GB ROCm Halo GRPO launcher."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "run_modelscope_rocm192_halo.sh"
WORK_ROOT = "/mnt/workspace/halo-grpo"


def test_bash_syntax_and_default_dry_run_skips_torch() -> None:
    assert SCRIPT.is_file()
    assert SCRIPT.stat().st_mode & stat.S_IXUSR

    syntax = subprocess.run(
        ["bash", "-n", str(SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert syntax.returncode == 0, syntax.stderr

    dry = subprocess.run(
        ["bash", str(SCRIPT), "--python", sys.executable],
        check=False,
        capture_output=True,
        text=True,
    )
    assert dry.returncode == 0, dry.stderr
    assert "mode=dry-run" in dry.stdout
    assert "image=ubuntu22.04-rocm7.2.3-py312-torch2.12.0-1.40.1" in dry.stdout
    assert f"work_root={WORK_ROOT}" in dry.stdout
    assert "configs/qwen3_8b_rocm_sdpa.yaml" in dry.stdout
    assert "attn_implementation=sdpa" in dry.stdout
    assert "halo_grpo.grpo_loss" in dry.stdout
    assert "halo_grpo.lora_recipe" in dry.stdout
    assert "halo_grpo.train_loop" in dry.stdout
    assert "halo_grpo.policy_verifier" in dry.stdout
    assert "torch_imported=false" in dry.stdout
    assert "policy_verifier=ok" in dry.stdout
    assert "hf-cache" in dry.stdout
    assert "checkpoints" in dry.stdout


def test_flags_are_order_independent_and_dry_run_wins() -> None:
    early = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--seed",
            "77",
            "--max-steps",
            "5",
            "--dry-run",
            "--mode",
            "train",
            "--python",
            sys.executable,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    late = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--mode=smoke",
            "--dry-run",
            "--max-steps",
            "5",
            "--seed",
            "77",
            "--python",
            sys.executable,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert early.returncode == 0, early.stderr
    assert late.returncode == 0, late.stderr
    for res in (early, late):
        assert "mode=dry-run" in res.stdout
        assert "seed=77" in res.stdout
        assert "max_steps=5" in res.stdout
        assert "torch_imported=false" in res.stdout


def test_script_enforces_rocm_sdpa_no_flash_attn_no_secrets() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert "set -euo pipefail" in text
    assert "torch.version.hip" in text
    assert "torch.cuda.is_available" in text
    assert "+cu" in text
    assert "7.2" in text
    assert "2.12" in text
    assert "attn_implementation" in text
    assert "sdpa" in text
    assert WORK_ROOT in text
    assert "HF_HOME" in text
    assert "TORCH_HOME" in text
    assert "--no-deps" in text
    assert "--constraint" in text

    hip_at = text.index("torch.version.hip")
    pip_at = text.index("pip install")
    assert hip_at < pip_at

    assert "pip install torch" not in text
    assert "dotenv" not in text
    assert "source " not in text
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        assert "flash-attn" not in stripped
        assert "flash_attn" not in stripped
        if "pip install" in stripped:
            assert "--no-deps" in stripped
            assert "torch" not in stripped


def _make_torch_stub(tmp_path: Path, version: str, hip: str | None, cuda_avail: bool) -> Path:
    stub = tmp_path / "python-stub"
    stub.write_text(
        textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            import sys
            import types

            code = sys.stdin.read() if len(sys.argv) > 1 and sys.argv[1] == "-" else ""
            torch_mod = types.ModuleType("torch")
            torch_mod.__version__ = {version!r}
            torch_mod.version = types.SimpleNamespace(hip={hip!r})
            torch_mod.cuda = types.SimpleNamespace(is_available=lambda: {cuda_avail!r})
            sys.modules["torch"] = torch_mod
            exec(compile(code, "<stub>", "exec"), {{}})
            """
        ),
        encoding="utf-8",
    )
    stub.chmod(0o755)
    return stub


def test_smoke_refuses_cuda_cu_build(tmp_path: Path) -> None:
    stub = _make_torch_stub(tmp_path, version="2.12.0+cu124", hip=None, cuda_avail=True)
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("HIP_VISIBLE_DEVICES", None)

    result = subprocess.run(
        ["bash", str(SCRIPT), "--python", str(stub), "--mode", "smoke"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 3, result.stderr
    assert "hip" in result.stderr.lower() or "+cu" in result.stderr.lower()


def test_smoke_refuses_empty_hip(tmp_path: Path) -> None:
    stub = _make_torch_stub(tmp_path, version="2.12.0", hip="", cuda_avail=True)
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("HIP_VISIBLE_DEVICES", None)

    result = subprocess.run(
        ["bash", str(SCRIPT), "--python", str(stub), "--mode", "smoke"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 3, result.stderr
    assert "torch.version.hip is empty" in result.stderr


def test_refuses_env_secret_paths_and_bad_mode() -> None:
    env_res = subprocess.run(
        ["bash", str(SCRIPT), "--config", "/tmp/.env", "--dry-run"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert env_res.returncode != 0
    assert "secret path" in env_res.stderr

    mode_res = subprocess.run(
        ["bash", str(SCRIPT), "--mode", "invalid"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert mode_res.returncode != 0
    assert "unknown mode" in mode_res.stderr
