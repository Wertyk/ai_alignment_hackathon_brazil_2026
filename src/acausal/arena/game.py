"""One-shot open-source Prisoner's Dilemma with explicit bot failures."""

import random
from dataclasses import dataclass
from threading import Lock
from typing import Literal

from ._policy import MAX_INT_BITS, MAX_SOURCE_BYTES, source_fits
from .sandbox import SandboxLimits, SandboxWorker

Move = Literal["C", "D"]
FailureReason = Literal["rejected", "timeout", "memory", "exception"]

T, R, P, S = 5, 3, 1, 0
PAYOFFS = {("C", "C"): (R, R), ("C", "D"): (S, T), ("D", "C"): (T, S), ("D", "D"): (P, P)}


@dataclass(frozen=True)
class BotFailure:
    reason: FailureReason
    detail: str


@dataclass(frozen=True)
class DecisionResult:
    move: Move
    failure: BotFailure | None
    sim_calls: int


@dataclass(frozen=True)
class MatchResult:
    moves: tuple[Move, Move]
    payoffs: tuple[int, int]
    failures: tuple[BotFailure | None, BotFailure | None]
    sim_calls: tuple[int, int]


def _validate_decision_inputs(source, opponent, seed, ctx):
    if type(source) is not str or type(opponent) is not str or type(seed) is not int:
        raise TypeError("expected two source strings and an integer seed")
    if type(ctx) is not int or ctx < 0 or ctx.bit_length() > MAX_INT_BITS:
        raise ValueError(f"ctx must be a nonnegative integer of at most {MAX_INT_BITS} bits")


class Arena:
    """Reuse a worker across matches, replacing it after process or resource failures."""

    def __init__(
        self, *, sim_budget: int = 256, max_depth: int = 64, limits: SandboxLimits | None = None
    ):
        if type(sim_budget) is not int or sim_budget < 0:
            raise ValueError("sim_budget must be a nonnegative integer")
        if type(max_depth) is not int or not 0 <= max_depth <= 64:
            raise ValueError("max_depth must be an integer between 0 and 64")
        self.sim_budget = sim_budget
        self.max_depth = max_depth
        self.limits = limits if limits is not None else SandboxLimits()
        self._worker = SandboxWorker(self.limits)
        self._lock = Lock()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self._lock:
            self._worker.close()

    def play(self, left: str, right: str, *, seed: int = 0, ctx: int = 0) -> MatchResult:
        """Play with independent simulation budgets and seeded RNGs for both sides."""
        _validate_decision_inputs(left, right, seed, ctx)
        match_rng = random.Random(seed)
        left_seed, right_seed = match_rng.getrandbits(64), match_rng.getrandbits(64)
        left_fits, right_fits = source_fits(left), source_fits(right)
        with self._lock:
            a = self._decide(left, left_fits, right if right_fits else "", left_seed, ctx)
            b = self._decide(right, right_fits, left if left_fits else "", right_seed, ctx)
        moves = a.move, b.move
        return MatchResult(
            moves, PAYOFFS[moves], (a.failure, b.failure), (a.sim_calls, b.sim_calls)
        )

    def probe(self, source: str, opponent: str, *, seed: int = 0, ctx: int = 0) -> DecisionResult:
        """Run just the first decision under the same rules as the left player in play."""
        _validate_decision_inputs(source, opponent, seed, ctx)
        decision_seed = random.Random(seed).getrandbits(64)
        with self._lock:
            return self._decide(
                source,
                source_fits(source),
                opponent if source_fits(opponent) else "",
                decision_seed,
                ctx,
            )

    def _decide(self, source, fits, opponent, seed, ctx):
        if not fits:
            failure = BotFailure(
                "rejected", f"source must be UTF-8 and at most {MAX_SOURCE_BYTES} bytes"
            )
            return DecisionResult("D", failure, 0)
        result = self._worker.decide(
            source, opponent, seed, self.sim_budget, self.max_depth, ctx=ctx
        )
        failure = BotFailure(result["reason"], result["detail"]) if result["reason"] else None
        return DecisionResult(result["move"], failure, result["calls"])
