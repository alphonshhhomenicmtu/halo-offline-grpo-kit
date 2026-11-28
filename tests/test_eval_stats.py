"""Exact pass@k combinatorics, seeded bootstrap intervals, and pending markdown."""

from __future__ import annotations

import math
import random

import pytest

from halo_grpo.eval_stats import (
    PENDING,
    EvalStatsError,
    PairedBootstrapResult,
    paired_bootstrap_ci,
    pass_at_k,
    render_ablation_markdown,
)


def _binomial_pass_at_k(n: int, c: int, k: int) -> float:
    if c <= 0:
        return 0.0
    if c >= n:
        return 1.0
    draws = k if k <= n else n
    if n - c < draws:
        return 1.0
    return 1.0 - math.comb(n - c, draws) / math.comb(n, draws)


def test_pass_at_k_matches_the_unbiased_binomial_ratio():
    cases = (
        (1, 1, 1),
        (5, 2, 1),
        (5, 2, 2),
        (8, 3, 1),
        (8, 3, 4),
        (10, 7, 4),
        (20, 1, 5),
        (40, 15, 8),
        (100, 40, 10),
    )
    for n, c, k in cases:
        assert pass_at_k(n, c, k) == pytest.approx(_binomial_pass_at_k(n, c, k), rel=1e-12, abs=1e-12)
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert pass_at_k(5, 3, 3) == 1.0


def test_pass_at_k_handles_no_correct_all_correct_and_k_above_n():
    assert pass_at_k(8, 0, 1) == 0.0
    assert pass_at_k(8, 0, 8) == 0.0
    assert pass_at_k(8, 0, 20) == 0.0
    assert pass_at_k(8, 8, 1) == 1.0
    assert pass_at_k(8, 8, 8) == 1.0
    assert pass_at_k(8, 9, 3) == 1.0
    assert pass_at_k(6, 2, 9) == pytest.approx(pass_at_k(6, 2, 6))
    assert pass_at_k(6, 2, 9) == pytest.approx(_binomial_pass_at_k(6, 2, 6))


def test_pass_at_k_rejects_non_positive_counts():
    with pytest.raises(EvalStatsError):
        pass_at_k(0, 0, 1)
    with pytest.raises(EvalStatsError):
        pass_at_k(4, -1, 1)
    with pytest.raises(EvalStatsError):
        pass_at_k(4, 1, 0)
    with pytest.raises(EvalStatsError):
        pass_at_k(True, 1, 1)  # type: ignore[arg-type]


def test_paired_bootstrap_is_deterministic_and_tracks_a_constant_shift():
    baseline = [0.1, 0.2, 0.4, 0.5, 0.0, 0.3]
    candidate = [value + 0.25 for value in baseline]
    first = paired_bootstrap_ci(baseline, candidate, n_resamples=2000, alpha=0.05, seed=42)
    second = paired_bootstrap_ci(baseline, candidate, n_resamples=2000, alpha=0.05, seed=42)
    assert first == second
    assert isinstance(first, PairedBootstrapResult)
    assert first.mean_delta == pytest.approx(0.25)
    assert first.ci_low == pytest.approx(0.25)
    assert first.ci_high == pytest.approx(0.25)
    assert first.win_rate == 1.0
    assert first.p_value_one_sided < 0.01

    other_seed = paired_bootstrap_ci(
        [0.0, 1.0, 0.2, 0.8, 0.4],
        [0.1, 0.7, 0.9, 0.3, 0.6],
        n_resamples=300,
        alpha=0.05,
        seed=42,
    )
    shifted_seed = paired_bootstrap_ci(
        [0.0, 1.0, 0.2, 0.8, 0.4],
        [0.1, 0.7, 0.9, 0.3, 0.6],
        n_resamples=300,
        alpha=0.05,
        seed=43,
    )
    assert other_seed != shifted_seed
    assert other_seed.ci_low <= other_seed.ci_high

    ties = paired_bootstrap_ci([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], n_resamples=200, seed=42)
    assert ties.mean_delta == 0.0
    assert ties.win_rate == 0.0
    assert ties.ci_low <= 0.0 <= ties.ci_high
    assert ties.p_value_one_sided > 0.2

    with pytest.raises(EvalStatsError):
        paired_bootstrap_ci([1.0], [1.0, 2.0])
    with pytest.raises(EvalStatsError):
        paired_bootstrap_ci([], [])


def test_bootstrap_interval_covers_a_known_shift_on_synthetic_scores():
    rng = random.Random(7)
    true_delta = 0.4
    hits = 0
    trials = 50
    width = 24
    for trial in range(trials):
        baseline = [rng.uniform(-1.0, 1.0) for _ in range(width)]
        candidate = [score + true_delta + rng.uniform(-0.5, 0.5) for score in baseline]
        result = paired_bootstrap_ci(
            baseline,
            candidate,
            n_resamples=600,
            alpha=0.05,
            seed=1_000 + trial,
        )
        observed = sum(right - left for left, right in zip(baseline, candidate, strict=True)) / width
        assert result.mean_delta == pytest.approx(observed)
        assert result.ci_low <= result.ci_high
        assert 0.0 <= result.win_rate <= 1.0
        assert 0.0 < result.p_value_one_sided <= 1.0
        if result.ci_low <= true_delta <= result.ci_high:
            hits += 1
    coverage = hits / trials
    assert coverage >= 0.85

    strong = paired_bootstrap_ci(
        [0.0, 0.2, 0.1, 0.4, 0.3, 0.5],
        [1.2, 1.5, 1.1, 1.8, 1.4, 1.6],
        n_resamples=800,
        alpha=0.05,
        seed=42,
    )
    assert strong.mean_delta > 0.0
    assert strong.ci_low > 0.0
    assert strong.win_rate == 1.0


def test_ablation_markdown_copies_real_summaries_and_marks_missing_runs_pending():
    rows = [
        {
            "schema": "halo-eval-summary-v1",
            "arm": "synthetic-baseline",
            "provenance": "offline-dry-run",
            "synthetic": True,
            "dry_run_only": True,
            "reported_metrics": {"pass_at_1": 0.25, "pass_at_8": 0.5},
        },
        {
            "schema": "halo-eval-summary-v1",
            "arm": "synthetic-candidate",
            "provenance": "offline-dry-run",
            "synthetic": True,
            "reported_metrics": {"pass_at_1": 0.5},
        },
        None,
        {"arm": "not-a-summary", "reported_metrics": {"pass_at_1": 0.99}},
    ]
    table = render_ablation_markdown(rows)
    assert table.splitlines()[0] == "| arm | provenance | pass_at_1 | pass_at_8 |"
    assert "| --- | --- | --- | --- |" in table
    assert "| synthetic-baseline | offline-dry-run | 0.25 | 0.5 |" in table
    assert "| synthetic-candidate | offline-dry-run | 0.5 | pending |" in table
    assert table.splitlines()[4] == "| pending | pending | pending | pending |"
    assert table.splitlines()[5] == "| pending | pending | pending | pending |"
    assert "0.99" not in table
    assert "does not invent scores" in table
    assert PENDING in table

    empty = render_ablation_markdown([])
    assert "| arm | provenance | scores |" in empty
    assert "| pending | pending | pending |" in empty
