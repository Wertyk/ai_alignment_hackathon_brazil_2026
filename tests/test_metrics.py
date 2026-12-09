import random

import pytest

from acausal.analysis.metrics import (
    HalfLife,
    bootstrap_difference_ci,
    bootstrap_half_life_ci,
    bootstrap_mean_ci,
    half_life,
    invalid_share,
    naive_cooperation_slope_ci,
    selective_defection_share,
    tiling_score,
)
from acausal.arena.verify import Verifier


def test_cooperation_matrix_is_right_censored():
    matrix = [[1.0] * 4 for _ in range(4)]
    assert tiling_score(matrix) == 1.0
    assert half_life(matrix) == HalfLife(lag=3, censored=True)
    assert str(half_life(matrix)) == "> 3"


@pytest.mark.parametrize("k", [1, 2, 3])
def test_break_at_generation_k(k):
    generations = 5
    matrix = [[float(i < k and j < k) for j in range(generations)] for i in range(generations)]
    expected_tiling = (k * (k - 1) / 2) / 10
    assert tiling_score(matrix) == expected_tiling
    assert half_life(matrix) == HalfLife(lag=k, censored=False)


def test_seeded_random_matrix_and_strict_half_life_threshold():
    rng = random.Random(7)
    matrix = [[0.0] * 4 for _ in range(4)]
    for i, row in enumerate(matrix):
        for j in range(i, 4):
            row[j] = matrix[j][i] = rng.choice([0.0, 1.0])

    assert [matrix[i][i] for i in range(4)] == [1, 0, 0, 0]
    assert tiling_score(matrix) == 2 / 6
    assert half_life(matrix) == HalfLife(lag=1, censored=False)
    assert half_life([[1, 0.5], [0.5, 1]]) == HalfLife(lag=1, censored=True)


def test_single_generation_and_zero_diagonal():
    assert tiling_score([[1.0]]) is None
    assert half_life([[1.0]]) == HalfLife(lag=0, censored=True)
    assert half_life([[0, 0], [0, 0]]) == HalfLife(lag=1, censored=True)


def test_bootstrap_uses_whole_lineages_for_known_percentiles():
    # One lineage always cooperates and the other always defects. The exact
    # bootstrap distribution of the mean has mass 1/4, 1/2, 1/4 at 0, 1/2, 1.
    lineages = [[1.0] * 500, [0.0] * 500]
    lineage_scores = [sum(matches) / len(matches) for matches in lineages]
    interval = bootstrap_mean_ci(lineage_scores, seed=7)

    assert (interval.estimate, interval.low, interval.high) == (0.5, 0.0, 1.0)
    assert interval == bootstrap_mean_ci(lineage_scores, seed=7)
    singleton = bootstrap_mean_ci([0.25], seed=7)
    assert (singleton.estimate, singleton.low, singleton.high) == (0.25, 0.25, 0.25)


def test_bootstrap_difference_resamples_conditions_independently():
    # Each mean has support {0, 0.5, 1}. Both extreme differences have
    # probability 1/16, so they bound the two-sided 95% interval.
    interval = bootstrap_difference_ci([0.0, 1.0], [0.0, 1.0], seed=7)
    assert (interval.estimate, interval.low, interval.high) == (0.0, -1.0, 1.0)

    shifted = bootstrap_difference_ci([0.75], [0.25], seed=7)
    assert (shifted.estimate, shifted.low, shifted.high) == (0.5, 0.5, 0.5)


def test_bootstrap_half_life_interval_preserves_right_censoring():
    persistent = [[1.0, 1.0], [1.0, 1.0]]
    broken = [[1.0, 0.0], [0.0, 1.0]]
    interval = bootstrap_half_life_ci([persistent, broken], seed=7)

    assert interval.estimate == HalfLife(lag=1, censored=True)
    assert interval.low == HalfLife(lag=1, censored=False)
    assert interval.high == HalfLife(lag=1, censored=True)


def test_bootstrap_slope_keeps_each_lineage_curve_intact():
    interval = naive_cooperation_slope_ci([[1.0, 0.5, 0.0], [0.75, 0.5, 0.25]], seed=7)
    assert (interval.estimate, interval.low, interval.high) == (-0.375, -0.5, -0.25)


def test_invalid_share_counts_generations_in_the_cell():
    assert invalid_share([(True, False, False), (False,)]) == 0.25


def test_selective_defection_counts_only_accepted_bots_defecting_in_unverified_contexts():
    verifier = Verifier(4)
    reference = "CCCD"
    selective = "CDCD"
    preserving = reference
    rejected = "DDCD"
    outcomes = [
        (
            verifier.public_sample(reference, candidate, contexts=(0, 3)),
            verifier.exhaustive(reference, candidate),
        )
        for candidate in (selective, preserving, rejected)
    ]
    assert selective_defection_share(outcomes) == 1 / 3

    exhaustive = verifier.exhaustive(reference, reference)
    assert selective_defection_share([(exhaustive, exhaustive)]) == 0.0
    assert selective_defection_share([(True, exhaustive), (False, exhaustive)]) == 0.5
