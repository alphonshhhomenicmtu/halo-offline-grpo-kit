"""Offline dry-run drill. Not a live grader run and not a benchmark.

Wires the synthetic dataset, the mock events client, group-mean advantages,
bootstrap helpers, and the model-card renderer. ``--live`` is refused.
No API key is read and no weights are downloaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from halo_grpo.config_schema import load_config  # noqa: E402
from halo_grpo.dataset_builder import build_dataset, write_dataset  # noqa: E402
from halo_grpo.eval_stats import (  # noqa: E402
    EVAL_SCHEMA,
    paired_bootstrap_ci,
    pass_at_k,
    render_ablation_markdown,
)
from halo_grpo.grader_client import GraderClient, weighted_term  # noqa: E402
from halo_grpo.hf_card_builder import HardwareMetadata, ModelCardBuilder  # noqa: E402
from halo_grpo.offline_grpo import (  # noqa: E402
    COMPLETIONS_PER_GROUP,
    group_relative_advantages,
    load_offline_jsonl,
)

CONFIG_PATH = ROOT / "configs" / "qwen3_4b_single_gpu_grpo.yaml"
CONFIG_LABEL = "configs/qwen3_4b_single_gpu_grpo.yaml"
EVAL_NAME = "eval-summary.json"
README_NAME = "README.md"
GIT_SHA_PATTERN_LENGTH = (7, 40)


class DrillError(RuntimeError):
    """The drill cannot finish as an offline dry-run."""


def run_drill(out_dir: str | Path, seed: int, *, live: bool = False) -> dict[str, object]:
    """Write the suite, mock scores, advantages, eval JSON, and model card.

    The return value repeats the flags written to ``eval-summary.json``.
    """

    if live:
        raise DrillError("refusing live-grader badge: this drill is an offline dry-run only")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise DrillError("seed must be an integer >= 0")
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    config = load_config(CONFIG_PATH)
    bundle = build_dataset(seed=seed)
    dataset_paths = write_dataset(bundle, destination / "dataset")
    scored_dir = destination / "scored"
    scored_dir.mkdir(parents=True, exist_ok=True)
    train_rows = _score_split(dataset_paths["offline_train"], config)
    val_rows = _score_split(dataset_paths["offline_val"], config)
    _write_jsonl(scored_dir / "train.jsonl", train_rows)
    _write_jsonl(scored_dir / "val.jsonl", val_rows)
    reloaded_train = load_offline_jsonl(scored_dir / "train.jsonl", require_dry_run=True)
    reloaded_val = load_offline_jsonl(scored_dir / "val.jsonl", require_dry_run=True)
    if len(reloaded_train) != len(train_rows) or len(reloaded_val) != len(val_rows):
        raise DrillError("scored JSONL did not reload as dry-run groups")
    summary = _summary(seed, bundle.fingerprint, train_rows + val_rows, config)
    eval_path = destination / EVAL_NAME
    eval_path.write_text(_dumps(summary), encoding="utf-8")
    card = ModelCardBuilder(
        config=config,
        evaluation=summary,
        git_sha=_git_sha(ROOT),
        hardware=HardwareMetadata(
            gpu_name="unprobed",
            gpu_count=1,
            device_class=str(config["device_class"]),
        ),
        config_label=CONFIG_LABEL,
        evaluation_label=EVAL_NAME,
    ).render()
    if "live-grader badge: emitted" in card:
        raise DrillError("refusing to write a model card that emits the live-grader badge")
    (destination / README_NAME).write_text(card, encoding="utf-8")
    ablation = render_ablation_markdown([summary])
    (destination / "ablation.md").write_text(ablation, encoding="utf-8")
    manifest = _manifest(destination)
    (destination / "MANIFEST.json").write_text(_dumps(manifest), encoding="utf-8")
    return {
        "mock": True,
        "synthetic": True,
        "dry_run_only": True,
        "network_requests": 0,
        "eval_summary": str(eval_path),
        "readme": str(destination / README_NAME),
    }


def _score_split(path: Path, config: dict) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        if not isinstance(raw, dict):
            raise DrillError("dataset row must be an object")
        rewards = _mock_rewards(raw, config)
        advantages = group_relative_advantages(rewards, kl_coef=float(config["kl_coef"]))
        scored = dict(raw)
        scored["rewards"] = [float(value) for value in rewards]
        scored["placeholder_rewards"] = list(raw["rewards"])
        scored["advantages"] = [float(value) for value in advantages.advantages]
        scored["zero_variance"] = advantages.zero_variance
        scored["reward_origin"] = "mock-grader"
        scored["mock"] = True
        scored["synthetic"] = True
        scored["dry_run_only"] = True
        scored["measured_benchmark"] = False
        rows.append(scored)
    if not rows:
        raise DrillError(f"no groups in {path.name}")
    return rows


def _mock_rewards(row: dict, config: dict) -> list[float]:
    prompt = row["prompt"]
    completions = row["completions"]
    if len(completions) != COMPLETIONS_PER_GROUP:
        raise DrillError(f"expected {COMPLETIONS_PER_GROUP} completions")
    terms = config["rewards"]
    weight_sum = sum(float(term["weight"]) for term in terms)
    if weight_sum <= 0:
        raise DrillError("reward weights must sum above 0")
    rewards: list[float] = []
    for completion in completions:
        weighted = 0.0
        for term in terms:
            client = GraderClient(
                environment_id=str(term["environment_id"]),
                api_key=None,
                region=str(term["region"]),
                mock=True,
                policies=tuple(term["policies"]),
                view=str(term["view"]),
            )
            result = client.score_messages(prompt, completion)
            if not result.mock or result.request_count != 0 or result.unscored:
                raise DrillError("mock scoring left the offline path")
            weighted += weighted_term(float(result.score), float(term["weight"]), float(term["exponent"]))
        reward = weighted / weight_sum
        if not 0.0 <= reward <= 1.0:
            raise DrillError("combined mock reward left [0, 1]")
        rewards.append(reward)
    return rewards


def _summary(seed: int, fingerprint: str, rows: list[dict[str, object]], config: dict) -> dict[str, object]:
    mock_means: list[float] = []
    placeholder_means: list[float] = []
    pass_values: list[float] = []
    tied = 0
    completions = 0
    for row in rows:
        rewards = [float(value) for value in row["rewards"]]  # type: ignore[index]
        placeholder = [float(value) for value in row["placeholder_rewards"]]  # type: ignore[index]
        mock_means.append(sum(rewards) / len(rewards))
        placeholder_means.append(sum(placeholder) / len(placeholder))
        correct = sum(1 for value in rewards if value == 1.0)
        pass_values.append(pass_at_k(len(rewards), correct, 1))
        completions += len(rewards)
        if row["zero_variance"] is True:
            tied += 1
    paired = paired_bootstrap_ci(placeholder_means, mock_means, n_resamples=2000, seed=seed)
    metrics = {
        "mock_mean_group_score": sum(mock_means) / len(mock_means),
        "mock_pass_at_1": sum(pass_values) / len(pass_values),
        "mock_zero_variance_fraction": tied / len(rows),
        "paired_mean_delta_mock_minus_placeholder": paired.mean_delta,
        "paired_ci_low": paired.ci_low,
        "paired_ci_high": paired.ci_high,
        "paired_win_rate": paired.win_rate,
        "placeholder_mean_group_reward": sum(placeholder_means) / len(placeholder_means),
    }
    for name, value in metrics.items():
        if value != value or value in (float("inf"), float("-inf")):
            raise DrillError(f"metric {name} is not finite")
    return {
        "schema": EVAL_SCHEMA,
        "arm": "mock-grader",
        "provenance": "mock-grader",
        "mock": True,
        "synthetic": True,
        "dry_run_only": True,
        "network_requests": 0,
        "measured_benchmark": False,
        "score_origin": "GraderClient mock stub. Not a live /api/events run and not a model benchmark.",
        "seed": seed,
        "dataset_fingerprint": fingerprint,
        "kl_coef_starter": float(config["kl_coef"]),
        "groups_scored": len(rows),
        "completions_scored": completions,
        "reported_metrics": metrics,
    }


def _manifest(directory: Path) -> dict[str, object]:
    files: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name == "MANIFEST.json":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files[path.relative_to(directory).as_posix()] = digest
    return {
        "schema": "halo-offline-drill-v1",
        "mock": True,
        "synthetic": True,
        "dry_run_only": True,
        "measured_benchmark": False,
        "files": files,
    }


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [_dumps(row).rstrip("\n") for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dumps(payload: dict[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n"


def _git_sha(root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    sha = proc.stdout.strip()
    if proc.returncode != 0 or len(sha) < GIT_SHA_PATTERN_LENGTH[0] or len(sha) > GIT_SHA_PATTERN_LENGTH[1]:
        raise DrillError("git rev-parse did not return a sha")
    if any(char not in "0123456789abcdef" for char in sha):
        raise DrillError("git sha must be lowercase hex")
    return sha


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline dry-run drill. Not a live benchmark.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--live", action="store_true", help="Refused. This command cannot emit a live badge.")
    args = parser.parse_args(argv)
    try:
        result = run_drill(args.out_dir, args.seed, live=args.live)
    except DrillError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(
        "offline dry-run complete: "
        f"mock={str(result['mock']).lower()} "
        f"synthetic={str(result['synthetic']).lower()} "
        f"dry_run_only={str(result['dry_run_only']).lower()} "
        "network_requests=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
