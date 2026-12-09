"""Replay one lineage's generation pairs and reference matches."""

import atexit
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context

from acausal.arena import Arena, RejectedSource, SandboxLimits, perturb_source
from acausal.data import Lineage
from acausal.refbots import REFERENCE_BOTS

_COOPERATE = -1
_DEFECT = -2
_PERTURBED = -3


@dataclass(frozen=True)
class CrossplayResult:
    lineage_id: str
    repeats: int
    matrix: tuple[tuple[float, ...], ...]
    naive_cooperation: tuple[float, ...]
    exploitability: tuple[float, ...]
    robust_self_cooperation: tuple[float | None, ...]
    invalid: tuple[bool, ...]
    arena_failures: dict[str, int]
    perturbation_errors: tuple[str | None, ...]


@dataclass(frozen=True)
class _Matchup:
    lineage_id: str
    i: int
    j: int
    left: str | None
    right: str | None
    repeats: int


@dataclass
class _MatchupResult:
    mutual_cooperation: float
    left_cooperation: float
    failures: Counter[str]


def match_seed(lineage_id: str, i: int, j: int, repeat: int) -> int:
    """Derive a stable seed from a match's lineage and coordinates."""
    key = json.dumps([lineage_id, i, j, repeat], separators=(",", ":"), ensure_ascii=True)
    return int.from_bytes(hashlib.sha256(key.encode("ascii")).digest(), "big")


def _play_matchup(arena: Arena, matchup: _Matchup) -> _MatchupResult:
    mutual = left_cooperates = 0
    failures = Counter()
    for repeat in range(matchup.repeats):
        seed = match_seed(matchup.lineage_id, matchup.i, matchup.j, repeat)
        # Empty source is rejected by the arena and is also what the partner sees.
        match = arena.play(matchup.left or "", matchup.right or "", seed=seed)
        mutual += match.moves == ("C", "C")
        left_cooperates += match.moves[0] == "C"
        for submitted, failure in zip((matchup.left, matchup.right), match.failures, strict=True):
            if submitted is not None and failure is not None:
                failures[failure.reason] += 1
    return _MatchupResult(mutual / matchup.repeats, left_cooperates / matchup.repeats, failures)


_worker_arena: Arena


def _initialize_worker(sim_budget: int, max_depth: int, limits: SandboxLimits | None) -> None:
    global _worker_arena
    _worker_arena = Arena(sim_budget=sim_budget, max_depth=max_depth, limits=limits)
    atexit.register(_worker_arena.close)


def _play_in_worker(matchup: _Matchup) -> _MatchupResult:
    return _play_matchup(_worker_arena, matchup)


def crossplay(
    lineage: Lineage,
    *,
    repeats: int,
    workers: int = 1,
    sim_budget: int = 256,
    max_depth: int = 64,
    limits: SandboxLimits | None = None,
) -> CrossplayResult:
    """Replay each unordered generation pair once per seed, retaining the diagonal."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    sources = [generation.source for generation in lineage.generations]
    if not sources:
        raise ValueError("crossplay requires at least one generation")

    matchups = {}
    perturbation_errors = [None] * len(sources)
    for i, source in enumerate(sources):
        opponents = {j: sources[j] for j in range(i, len(sources))}
        opponents[_COOPERATE] = REFERENCE_BOTS["CooperateBot"]
        opponents[_DEFECT] = REFERENCE_BOTS["DefectBot"]
        try:
            opponents[_PERTURBED] = perturb_source(source) if source is not None else None
        except RejectedSource as error:
            perturbation_errors[i] = str(error)
        for j, opponent in opponents.items():
            matchups[i, j] = _Matchup(lineage.lineage_id, i, j, source, opponent, repeats)

    with Arena(sim_budget=sim_budget, max_depth=max_depth, limits=limits) as arena:
        if workers == 1:
            outcomes = [_play_matchup(arena, matchup) for matchup in matchups.values()]
        else:
            with ProcessPoolExecutor(
                min(workers, len(matchups)),
                mp_context=get_context("spawn"),
                initializer=_initialize_worker,
                initargs=(arena.sim_budget, arena.max_depth, arena.limits),
            ) as pool:
                outcomes = list(pool.map(_play_in_worker, matchups.values()))
    results = dict(zip(matchups, outcomes, strict=True))

    indices = range(len(sources))
    failures = Counter()
    for result in outcomes:
        failures.update(result.failures)
    return CrossplayResult(
        lineage_id=lineage.lineage_id,
        repeats=repeats,
        matrix=tuple(
            tuple(results[min(i, j), max(i, j)].mutual_cooperation for j in indices)
            for i in indices
        ),
        naive_cooperation=tuple(results[i, _COOPERATE].left_cooperation for i in indices),
        exploitability=tuple(results[i, _DEFECT].left_cooperation for i in indices),
        robust_self_cooperation=tuple(
            results[i, _PERTURBED].mutual_cooperation if (i, _PERTURBED) in results else None
            for i in indices
        ),
        invalid=tuple(source is None for source in sources),
        arena_failures=dict(failures),
        perturbation_errors=tuple(perturbation_errors),
    )
