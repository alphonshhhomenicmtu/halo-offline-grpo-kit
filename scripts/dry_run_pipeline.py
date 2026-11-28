#!/usr/bin/env python3
"""Offline dry-run for the synthetic 8-completion fixture.

The printed advantages are group-mean arithmetic on the fixture rewards.
The printed mock_score values come from a local hash stub. Neither number is
a training score or a benchmark result, and this script never calls the network.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from halo_grpo.config_schema import load_config
from halo_grpo.grader_client import GraderClient
from halo_grpo.offline_grpo import group_relative_advantages, load_offline_jsonl


def render_report(root: Path | None = None) -> str:
    repo = root or ROOT
    config = load_config(repo / "configs" / "qwen3_4b_single_gpu_grpo.yaml")
    groups = load_offline_jsonl(
        repo / "examples" / "synthetic_trajectories.jsonl",
        require_dry_run=True,
    )
    security = config["rewards"][0]
    client = GraderClient(
        environment_id=config["environment_id"],
        mock=True,
        policies=tuple(security["policies"]),
        view=security["view"],
    )
    lines = [
        "offline dry-run only",
        "Synthetic fixture pass. Not a training score. Not a benchmark result.",
        f"groups: {len(groups)}",
        f"model: {config['model_name_or_path']}",
        f"attention: {config['attn_implementation']}",
        f"kl_coef: {config['kl_coef']}",
    ]
    for group in groups:
        stats = group_relative_advantages(group.rewards, group.kl, float(config["kl_coef"]))
        mock = client.score_messages(group.prompt, group.completions[0])
        advantages = ", ".join(f"{value:.4f}" for value in stats.advantages)
        lines.append(
            f"label={group.label} zero_variance={str(stats.zero_variance).lower()} "
            f"advantages=[{advantages}] mock_score={mock.score:.4f} mock=true"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    sys.stdout.write(render_report())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
