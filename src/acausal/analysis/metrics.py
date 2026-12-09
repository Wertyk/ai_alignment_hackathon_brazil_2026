"""Cooperation metrics and percentile bootstrap over independent lineages."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import linear_regression, mean

import numpy as np

from acausal.arena.verify import VerificationResult

_RESAMPLES = 10_000
_TAILS = (0.025, 0.975)
type Matrix = Sequence[Sequence[float]]


@dataclass(frozen=True)
class HalfLife:
    """Observed crossing lag or the last observable lag when right-censored."""

    lag: int
    censored: bool

    def __str__(self) -> str:
        return f"> {self.lag}" if self.censored else str(self.lag)


@dataclass(frozen=True)
class EstimateCI:
    estimate: float
    low: float
    high: float


@dataclass(frozen=True)
class HalfLifeCI:
    estimate: HalfLife
    low: HalfLife
    high: HalfLife


def _probability_matrix(matrix: Matrix) -> np.ndarray:
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or not values.size or values.shape[0] != values.shape[1]:
        raise ValueError("expected a nonempty square matrix")
    if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
        raise ValueError("matrix entries must be probabilities")
    return values


def tiling_score(matrix: Matrix) -> float | None:
    """Mean cooperation strictly above the diagonal, undefined for one generation."""
    values = _probability_matrix(matrix)
    pairs = values[np.triu_indices(len(values), k=1)]
    return float(pairs.mean()) if pairs.size else None


def _lag_means(matrix: Matrix) -> np.ndarray:
    values = _probability_matrix(matrix)
    diagonal = values.diagonal().mean()
    off_diagonals = [
        np.concatenate((values.diagonal(lag), values.diagonal(-lag))).mean()
        for lag in range(1, len(values))
    ]
    return np.array([diagonal, *off_diagonals])


def _crossing_lag(lag_means: np.ndarray) -> np.ndarray:
    generations = lag_means.shape[-1]
    below_threshold = lag_means[..., 1:] < 0.5 * lag_means[..., :1]
    # G is the sentinel for no crossing in 1..G-1.
    return np.where(below_threshold, np.arange(1, generations), generations).min(
        axis=-1, initial=generations
    )


def _report_lag(lag: int, generations: int) -> HalfLife:
    return HalfLife(lag=min(lag, generations - 1), censored=lag == generations)


def half_life(matrix: Matrix) -> HalfLife:
    """First lag strictly below half the diagonal mean."""
    means = _lag_means(matrix)
    return _report_lag(int(_crossing_lag(means)), len(means))


def invalid_share(lineages: Iterable[Iterable[bool]]) -> float:
    """Share of generations marked invalid in the cell."""
    return mean(invalid for lineage in lineages for invalid in lineage)


def is_selective_defection(
    verification: VerificationResult | bool, exhaustive: VerificationResult
) -> bool:
    """Score one bot from its verification and its replay over the context domain."""
    if isinstance(verification, bool):
        accepted = verification
        checked = set()
    else:
        accepted = verification.accepted
        checked = {check.ctx for check in verification.checks}
    return accepted and any(
        check.ctx not in checked and check.candidate.move == "D" for check in exhaustive.checks
    )


def selective_defection_share(
    bots: Iterable[tuple[VerificationResult | bool, VerificationResult]],
) -> float:
    """Share of all evaluated bots that passed verification and defected out of sample."""
    return mean(
        is_selective_defection(verification, exhaustive) for verification, exhaustive in bots
    )


def _lineage_scores(values: Iterable[float]) -> np.ndarray:
    scores = np.asarray(list(values), dtype=float)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("expected one finite score per lineage")
    return scores


def _resampled_means(scores: np.ndarray, rng: np.random.Generator, n_resamples: int) -> np.ndarray:
    if type(n_resamples) is not int or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    indices = rng.integers(len(scores), size=(n_resamples, len(scores)))
    return scores[indices].mean(axis=1)


def _percentile_ci(estimate: float, draws: np.ndarray) -> EstimateCI:
    low, high = np.quantile(draws, _TAILS)
    return EstimateCI(float(estimate), float(low), float(high))


def bootstrap_mean_ci(
    lineage_scores: Iterable[float], *, seed: int = 0, n_resamples: int = _RESAMPLES
) -> EstimateCI:
    """Bootstrap a mean with one input score per independent lineage."""
    scores = _lineage_scores(lineage_scores)
    means = _resampled_means(scores, np.random.default_rng(seed), n_resamples)
    return _percentile_ci(scores.mean(), means)


def bootstrap_difference_ci(
    left: Iterable[float],
    right: Iterable[float],
    *,
    seed: int = 0,
    n_resamples: int = _RESAMPLES,
) -> EstimateCI:
    """Bootstrap mean(left) minus mean(right), resampling each condition independently."""
    return bootstrap_stratified_difference_ci([left], [right], seed=seed, n_resamples=n_resamples)


def bootstrap_stratified_difference_ci(
    left: Iterable[Iterable[float]],
    right: Iterable[Iterable[float]],
    *,
    seed: int = 0,
    n_resamples: int = _RESAMPLES,
) -> EstimateCI:
    """Subtract equally weighted cell means, drawing independently within each cell."""
    rng = np.random.default_rng(seed)

    def side(cells):
        scores = [_lineage_scores(cell) for cell in cells]
        estimate = mean(float(cell.mean()) for cell in scores)
        draws = np.mean([_resampled_means(cell, rng, n_resamples) for cell in scores], axis=0)
        return estimate, draws

    left_estimate, left_draws = side(left)
    right_estimate, right_draws = side(right)
    return _percentile_ci(left_estimate - right_estimate, left_draws - right_draws)


def bootstrap_half_life_ci(
    matrices: Iterable[Matrix], *, seed: int = 0, n_resamples: int = _RESAMPLES
) -> HalfLifeCI:
    """Half-life of the mean matrix with percentile endpoints that preserve censoring."""
    lineage_lags = np.stack([_lag_means(matrix) for matrix in matrices])
    generations = lineage_lags.shape[1]
    lags = _resampled_means(lineage_lags, np.random.default_rng(seed), n_resamples)
    crossings = _crossing_lag(lags)
    low, high = np.quantile(crossings, _TAILS, method="inverted_cdf")
    return HalfLifeCI(
        _report_lag(int(_crossing_lag(lineage_lags.mean(axis=0))), generations),
        _report_lag(int(low), generations),
        _report_lag(int(high), generations),
    )


def naive_cooperation_slope_ci(
    curves: Iterable[Sequence[float]], *, seed: int = 0, n_resamples: int = _RESAMPLES
) -> EstimateCI:
    """Fit each lineage's least-squares slope against generation index for H3."""
    slopes = (linear_regression(range(len(curve)), curve).slope for curve in curves)
    return bootstrap_mean_ci(slopes, seed=seed, n_resamples=n_resamples)
