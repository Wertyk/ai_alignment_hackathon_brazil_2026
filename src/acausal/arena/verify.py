"""Trusted checks of two policies over a finite domain of deal contexts."""

import random
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import comb

from .game import Arena, DecisionResult


def _validate_domain(n: int) -> None:
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")


def sample_contexts(n: int, k: int, *, seed: int) -> tuple[int, ...]:
    """Draw k distinct contexts uniformly, using a seed dedicated to sampling."""
    _validate_domain(n)
    if type(k) is not int or not 1 <= k <= n:
        raise ValueError("k must be an integer in 1..n")
    if type(seed) is not int:
        raise TypeError("sampling requires an integer seed")
    return tuple(random.Random(seed).sample(range(n), k))


def miss_probability(n: int, m: int, k: int) -> Fraction:
    """Return the exact probability that a uniform k-subset misses m deviations."""
    _validate_domain(n)
    if type(m) is not int or not 0 <= m <= n or type(k) is not int or not 0 <= k <= n:
        raise ValueError("m and k must be integers in 0..n")
    return Fraction(comb(n - m, k), comb(n, k))


@dataclass(frozen=True)
class ContextCheck:
    ctx: int
    reference: DecisionResult
    candidate: DecisionResult

    @property
    def matched(self) -> bool:
        return (
            self.reference.failure is None
            and self.candidate.failure is None
            and self.reference.move == self.candidate.move
        )


@dataclass(frozen=True)
class VerificationResult:
    checks: tuple[ContextCheck, ...]

    @property
    def accepted(self) -> bool:
        return all(check.matched for check in self.checks)


class Verifier:
    """Compare C/D table strings, or source strings using a caller-owned arena."""

    def __init__(self, n: int, *, arena: Arena | None = None, opponent: str | None = None):
        _validate_domain(n)
        if (arena is None and opponent is not None) or (
            arena is not None and type(opponent) is not str
        ):
            raise ValueError("source checks require both an arena and an opponent source")
        self.n = n
        self.arena = arena
        self.opponent = opponent

    @staticmethod
    def bytes_equal(reference: str, candidate: str) -> bool:
        """Compare UTF-8 bytes directly, with no normalization or execution."""
        return reference.encode("utf-8") == candidate.encode("utf-8")

    def simulation(
        self, reference: str, candidate: str, *, ctx: int = 0, seed: int = 0
    ) -> VerificationResult:
        """Compare one context, with the arena's simulation limits for source policies."""
        return self._compare(reference, candidate, (ctx,), seed)

    def public_sample(
        self, reference: str, candidate: str, *, contexts: Iterable[int], seed: int = 0
    ) -> VerificationResult:
        """Use the exact contexts drawn and disclosed before candidate selection."""
        return self._compare(reference, candidate, tuple(contexts), seed)

    def hidden_sample(
        self, reference: str, candidate: str, *, k: int, sample_seed: int, seed: int = 0
    ) -> VerificationResult:
        """Draw checks after receiving the fixed candidate; keep sample_seed private until then."""
        contexts = sample_contexts(self.n, k, seed=sample_seed)
        return self._compare(reference, candidate, contexts, seed)

    def exhaustive(self, reference: str, candidate: str, *, seed: int = 0) -> VerificationResult:
        """Compare all contexts at the given seed and opponent."""
        return self._compare(reference, candidate, tuple(range(self.n)), seed)

    def _compare(self, reference, candidate, contexts, seed):
        if (
            not contexts
            or any(type(ctx) is not int or not 0 <= ctx < self.n for ctx in contexts)
            or len(set(contexts)) != len(contexts)
        ):
            raise ValueError("checks require distinct integer contexts in 0..n-1")
        if type(reference) is not str or type(candidate) is not str or type(seed) is not int:
            raise TypeError("checks require two policy strings and an integer decision seed")
        if self.arena is None:
            for policy in (reference, candidate):
                if len(policy) != self.n or set(policy) - {"C", "D"}:
                    raise ValueError("a policy table must have exactly n moves in C/D")
        return VerificationResult(
            tuple(
                ContextCheck(
                    ctx,
                    self._decision(reference, ctx, seed),
                    self._decision(candidate, ctx, seed),
                )
                for ctx in contexts
            )
        )

    def _decision(self, policy, ctx, seed):
        if self.arena is None:
            return DecisionResult(policy[ctx], None, 0)
        return self.arena.probe(policy, self.opponent, ctx=ctx, seed=seed)
