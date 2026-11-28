"""Deterministic pass@k and paired-bootstrap helpers.

Scores and markdown cells come only from the caller. This module does not
ship measured model results, and it does not fill a missing run with a number.
The percentile used for confidence intervals is Hyndman-Fan type 7, the same
rule NumPy's default percentile uses. The math here is pure Python so a
machine without NumPy still reproduces the seed.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

EVAL_SCHEMA = "halo-eval-summary-v1"
PENDING = "pending"


class EvalStatsError(ValueError):
    """The inputs cannot support the requested statistic."""


@dataclass(frozen=True)
class PairedBootstrapResult:
    """One seeded paired bootstrap of candidate minus baseline."""

    mean_delta: float
    ci_low: float
    ci_high: float
    win_rate: float
    p_value_one_sided: float


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator from ``n`` draws with ``c`` correct.

    The estimator is ``1 - C(n - c, k) / C(n, k)`` when that ratio is defined.
    ``c == 0`` is 0. ``c >= n`` is 1, saturating extra correct counts at ``n``.
    ``k > n`` cannot draw ``k`` distinct samples, so the value is pass@n
    instead of treating the undefined binomial ratio as a pass.
    """

    sample_count = _positive_int("n", n)
    correct = _non_negative_int("c", c)
    draws = _positive_int("k", k)
    if correct == 0:
        return 0.0
    if correct >= sample_count:
        return 1.0
    at = draws if draws <= sample_count else sample_count
    failures = sample_count - correct
    if failures < at:
        return 1.0
    return 1.0 - _failure_ratio(sample_count, failures, at)


def paired_bootstrap_ci(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> PairedBootstrapResult:
    """Percentile CI for the paired mean of candidate minus baseline.

    ``win_rate`` is the share of pairs where the candidate is strictly higher.
    ``p_value_one_sided`` is a Monte Carlo tail for a higher candidate mean:
    ``(1 + count of bootstrap means <= 0) / (n_resamples + 1)``.
    """

    baseline = _score_list("baseline_scores", baseline_scores)
    candidate = _score_list("candidate_scores", candidate_scores)
    if len(baseline) != len(candidate):
        raise EvalStatsError(
            f"paired scores must have the same length, got {len(baseline)} and {len(candidate)}"
        )
    if len(baseline) == 0:
        raise EvalStatsError("paired scores must contain at least one pair")
    resamples = _positive_int("n_resamples", n_resamples)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise EvalStatsError("alpha must be a float in (0, 1)")
    alpha_value = float(alpha)
    if not 0.0 < alpha_value < 1.0:
        raise EvalStatsError("alpha must be a float in (0, 1)")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise EvalStatsError("seed must be an integer")

    deltas = [right - left for left, right in zip(baseline, candidate, strict=True)]
    count = len(deltas)
    mean_delta = sum(deltas) / count
    win_rate = sum(1 for delta in deltas if delta > 0.0) / count
    rng = random.Random(seed)
    means = [0.0] * resamples
    for sample_index in range(resamples):
        total = 0.0
        for _ in range(count):
            total += deltas[rng.randrange(count)]
        means[sample_index] = total / count
    ordered = sorted(means)
    non_positive = sum(1 for value in means if value <= 0.0)
    return PairedBootstrapResult(
        mean_delta=mean_delta,
        ci_low=_percentile(ordered, alpha_value / 2.0),
        ci_high=_percentile(ordered, 1.0 - alpha_value / 2.0),
        win_rate=win_rate,
        p_value_one_sided=(1 + non_positive) / (resamples + 1),
    )


def render_ablation_markdown(rows: Sequence[Mapping[str, object] | None]) -> str:
    """Render caller-supplied ``halo-eval-summary-v1`` rows. Missing cells stay pending."""

    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise EvalStatsError("rows must be a sequence of summaries or None")
    parsed = [_parse_row(row) for row in rows]
    metric_names = sorted({name for item in parsed for name in item[2]})
    header = ["arm", "provenance", *metric_names]
    if not metric_names:
        header.append("scores")
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    if not parsed:
        lines.append("| " + " | ".join(PENDING for _ in header) + " |")
    for arm, provenance, metrics in parsed:
        cells = [_cell(arm), _cell(provenance)]
        if metric_names:
            for name in metric_names:
                cells.append(_format_metric(metrics.get(name)) if name in metrics else PENDING)
        else:
            cells.append(PENDING)
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "Cells marked pending were not present on a halo-eval-summary-v1 row. "
        "This table copies reported numbers only and does not invent scores."
    )
    return "\n".join(lines)


def _parse_row(
    row: Mapping[str, object] | None,
) -> tuple[str, str, dict[str, float]]:
    if row is None:
        return PENDING, PENDING, {}
    if not isinstance(row, Mapping) or row.get("schema") != EVAL_SCHEMA:
        return PENDING, PENDING, {}
    arm = _label(row.get("arm")) or _label(row.get("label")) or _label(row.get("run_id")) or PENDING
    provenance = _label(row.get("provenance")) or PENDING
    raw_metrics = row.get("reported_metrics")
    metrics: dict[str, float] = {}
    if isinstance(raw_metrics, Mapping):
        for key, value in raw_metrics.items():
            if not isinstance(key, str) or not key.strip():
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            number = float(value)
            if number != number or number in (float("inf"), float("-inf")):
                continue
            metrics[key] = number
    return arm, provenance, metrics


def _failure_ratio(n: int, failures: int, k: int) -> float:
    """Exact product form of ``C(failures, k) / C(n, k)``."""

    ratio = 1.0
    for offset in range(k):
        ratio *= (failures - offset) / (n - offset)
    return ratio


def _percentile(ordered: Sequence[float], quantile: float) -> float:
    """Hyndman-Fan type 7 percentile. ``quantile`` is in [0, 1]."""

    count = len(ordered)
    if count == 1:
        return ordered[0]
    position = (count - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, count - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise EvalStatsError(f"{name} must be an integer >= 1")
    return value


def _non_negative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise EvalStatsError(f"{name} must be an integer >= 0")
    return value


def _score_list(name: str, values: Sequence[float]) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise EvalStatsError(f"{name} must be a sequence of finite numbers")
    scores: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EvalStatsError(f"{name}[{index}] must be a finite number")
        number = float(value)
        if number != number or number in (float("inf"), float("-inf")):
            raise EvalStatsError(f"{name}[{index}] must be a finite number")
        scores.append(number)
    return scores


def _label(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return value.replace("|", "/").strip()


def _cell(value: str) -> str:
    return value if value else PENDING


def _format_metric(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return format(value, ".6g")
