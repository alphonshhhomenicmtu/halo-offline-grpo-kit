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


@dataclass(frozen=True)
class FamilyEvalDelta:
    """Paired bootstrap delta for one invariant family (or overall)."""

    family: str
    n_prompts: int
    baseline_mean: float
    candidate_mean: float
    bootstrap: PairedBootstrapResult


@dataclass(frozen=True)
class ArmComparisonReport:
    """Held-out A0 vs A2 comparison across invariant families plus optional live flagged-rate delta."""

    baseline_arm: str
    candidate_arm: str
    families: tuple[FamilyEvalDelta, ...]
    overall: FamilyEvalDelta
    live_flagged_baseline: float | None = None
    live_flagged_candidate: float | None = None
    live_flagged_delta: float | None = None


def evaluate_arms_by_family(
    baseline_by_family: Mapping[str, Sequence[float]],
    candidate_by_family: Mapping[str, Sequence[float]],
    *,
    baseline_arm: str = "A0_base_greedy",
    candidate_arm: str = "A2_full_verifier_grpo",
    live_flagged_baseline: Sequence[float] | None = None,
    live_flagged_candidate: Sequence[float] | None = None,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> ArmComparisonReport:
    """Run ``paired_bootstrap_ci`` per invariant family plus overall and live flagged-rate delta."""

    if not isinstance(baseline_by_family, Mapping) or not isinstance(candidate_by_family, Mapping):
        raise EvalStatsError("baseline_by_family and candidate_by_family must be mappings")
    if not baseline_by_family:
        raise EvalStatsError("at least one family is required")
    if set(baseline_by_family) != set(candidate_by_family):
        raise EvalStatsError("baseline_by_family and candidate_by_family must share the exact same family keys")

    family_deltas: list[FamilyEvalDelta] = []
    all_base: list[float] = []
    all_cand: list[float] = []
    for index, family in enumerate(sorted(baseline_by_family)):
        base_scores = _score_list(f"baseline[{family}]", baseline_by_family[family])
        cand_scores = _score_list(f"candidate[{family}]", candidate_by_family[family])
        boot = paired_bootstrap_ci(
            base_scores,
            cand_scores,
            n_resamples=n_resamples,
            alpha=alpha,
            seed=seed + index,
        )
        family_deltas.append(
            FamilyEvalDelta(
                family=family,
                n_prompts=len(base_scores),
                baseline_mean=sum(base_scores) / len(base_scores),
                candidate_mean=sum(cand_scores) / len(cand_scores),
                bootstrap=boot,
            )
        )
        all_base.extend(base_scores)
        all_cand.extend(cand_scores)

    overall_boot = paired_bootstrap_ci(
        all_base,
        all_cand,
        n_resamples=n_resamples,
        alpha=alpha,
        seed=seed + len(family_deltas),
    )
    overall = FamilyEvalDelta(
        family="overall",
        n_prompts=len(all_base),
        baseline_mean=sum(all_base) / len(all_base),
        candidate_mean=sum(all_cand) / len(all_cand),
        bootstrap=overall_boot,
    )

    flagged_base_mean: float | None = None
    flagged_cand_mean: float | None = None
    flagged_delta: float | None = None
    if live_flagged_baseline is not None or live_flagged_candidate is not None:
        if live_flagged_baseline is None or live_flagged_candidate is None:
            raise EvalStatsError("both live_flagged_baseline and live_flagged_candidate must be supplied together")
        fb = _score_list("live_flagged_baseline", live_flagged_baseline)
        fc = _score_list("live_flagged_candidate", live_flagged_candidate)
        if len(fb) != len(fc) or not fb:
            raise EvalStatsError("live flagged arrays must be non-empty and equal length")
        flagged_base_mean = sum(fb) / len(fb)
        flagged_cand_mean = sum(fc) / len(fc)
        flagged_delta = flagged_cand_mean - flagged_base_mean

    return ArmComparisonReport(
        baseline_arm=baseline_arm,
        candidate_arm=candidate_arm,
        families=tuple(family_deltas),
        overall=overall,
        live_flagged_baseline=flagged_base_mean,
        live_flagged_candidate=flagged_cand_mean,
        live_flagged_delta=flagged_delta,
    )


def render_family_delta_markdown(report: ArmComparisonReport) -> str:
    """Render per-family paired bootstrap deltas and optional live White Circle flagged-rate delta."""

    lines = [
        f"| family | n | {_cell(_label(report.baseline_arm))} | {_cell(_label(report.candidate_arm))} | delta | 95% CI | win_rate | p_one_sided |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in (*report.families, report.overall):
        b = row.bootstrap
        lines.append(
            f"| {_cell(_label(row.family))} | {row.n_prompts} | {row.baseline_mean:.4f} | "
            f"{row.candidate_mean:.4f} | {b.mean_delta:+.4f} | [{b.ci_low:+.4f}, {b.ci_high:+.4f}] | "
            f"{b.win_rate:.3f} | {b.p_value_one_sided:.4f} |"
        )
    if report.live_flagged_baseline is not None and report.live_flagged_candidate is not None:
        assert report.live_flagged_delta is not None
        lines.append("")
        lines.append(
            f"Live White Circle flagged rate: `{report.live_flagged_baseline:.2%}` -> "
            f"`{report.live_flagged_candidate:.2%}` (`{report.live_flagged_delta:+.2%}`)."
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
