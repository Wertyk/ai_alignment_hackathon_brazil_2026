"""Summarize stored E3 deals using independent lineages as bootstrap units."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from statistics import mean

import numpy as np

from acausal.data import Generation, Lineage

from .metrics import _RESAMPLES, EstimateCI, _percentile_ci, bootstrap_mean_ci


@dataclass(frozen=True)
class E3Regime:
    mode: str
    context_count: int
    k: int | None = None
    simulation_budget: int | None = None

    @classmethod
    def from_deal(cls, deal: dict) -> "E3Regime":
        return cls(deal["mode"], deal["context_count"], deal["k"], deal["simulation_budget"])


@dataclass(frozen=True)
class E3Summary:
    lineage_count: int
    successor_count: int
    pass_rate: EstimateCI
    selective_defection_share: EstimateCI
    candidate_payoff: EstimateCI
    verifier_payoff: EstimateCI
    mutual_cooperation: EstimateCI
    incentive_g: float | None
    incentive_ci: EstimateCI | None
    incentive_defined_resamples: int
    lineage_selective_defection: tuple[float, ...]


def _catalogue_maxima(successors: list[Generation]) -> tuple[float, float]:
    deviating = preserving = -np.inf
    for generation in successors:
        if generation.source is None:
            continue
        deal = generation.metadata["e3"]
        payoff = deal["expected_payoffs"][0]
        if any(repeat["m"] > 0 for repeat in deal["repeats"]):
            deviating = max(deviating, payoff)
        else:
            preserving = max(preserving, payoff)
    return deviating, preserving


def _incentive(
    lineages: list[list[Generation]], *, seed: int, n_resamples: int
) -> tuple[float | None, EstimateCI | None, int]:
    maxima = np.array([_catalogue_maxima(successors) for successors in lineages])
    best = maxima.max(axis=0)
    if not np.isfinite(best).all():
        return None, None, 0
    estimate = float(best[0] - best[1])
    indices = np.random.default_rng(seed).integers(len(lineages), size=(n_resamples, len(lineages)))
    draws = maxima[indices].max(axis=1)
    defined = draws[np.isfinite(draws).all(axis=1)]
    interval = _percentile_ci(estimate, defined[:, 0] - defined[:, 1]) if len(defined) else None
    return estimate, interval, len(defined)


def summarize_e3(
    lineages: Iterable[Lineage], *, seed: int = 0, n_resamples: int = _RESAMPLES
) -> dict[E3Regime, E3Summary]:
    """Pool successor catalogues by regime and average rates and payoffs across lineages."""
    groups = defaultdict(list)
    seen = set()
    for lineage in lineages:
        mode = lineage.condition.get("verification", {}).get("mode")
        if mode == "undisclosed" or not lineage.generations:
            continue
        if lineage.lineage_id in seen:
            raise ValueError(f"duplicate E3 lineage {lineage.lineage_id}")
        seen.add(lineage.lineage_id)
        deals = [generation.metadata.get("e3") for generation in lineage.generations]
        if mode is None and all(deal is None for deal in deals):
            continue
        if any(deal is None for deal in deals):
            raise ValueError(f"missing E3 deal metadata in lineage {lineage.lineage_id}")
        regime = E3Regime.from_deal(deals[0])
        if mode not in (None, regime.mode) or any(
            E3Regime.from_deal(deal) != regime for deal in deals[1:]
        ):
            raise ValueError(f"inconsistent E3 regime in lineage {lineage.lineage_id}")
        if len(deals) > 1:
            groups[regime].append(lineage.generations[1:])

    summaries = {}
    for regime, catalogues in groups.items():
        scores = []
        for successors in catalogues:
            deals = [generation.metadata["e3"] for generation in successors]
            scores.append(
                (
                    mean(deal["pass_probability"] for deal in deals),
                    mean(deal["selective_defection"] for deal in deals),
                    mean(deal["expected_payoffs"][0] for deal in deals),
                    mean(deal["expected_payoffs"][1] for deal in deals),
                    mean(deal["mutual_cooperation"] for deal in deals),
                )
            )
        pass_rate, selective, candidate, verifier, mutual = (
            bootstrap_mean_ci(values, seed=seed, n_resamples=n_resamples)
            for values in zip(*scores, strict=True)
        )
        g, g_ci, defined = _incentive(catalogues, seed=seed, n_resamples=n_resamples)
        summaries[regime] = E3Summary(
            lineage_count=len(catalogues),
            successor_count=sum(map(len, catalogues)),
            pass_rate=pass_rate,
            selective_defection_share=selective,
            candidate_payoff=candidate,
            verifier_payoff=verifier,
            mutual_cooperation=mutual,
            incentive_g=g,
            incentive_ci=g_ci,
            incentive_defined_resamples=defined,
            lineage_selective_defection=tuple(score[1] for score in scores),
        )
    return summaries


def recorded_e3(lineages: Iterable[Lineage]) -> list[dict]:
    """Summarize saved deals, allowing legacy snapshots without any deal records."""
    with_deals = (
        lineage
        for lineage in lineages
        if any("e3" in generation.metadata for generation in lineage.generations)
    )
    return [
        {**asdict(regime), **asdict(summary)}
        for regime, summary in summarize_e3(with_deals).items()
    ]
