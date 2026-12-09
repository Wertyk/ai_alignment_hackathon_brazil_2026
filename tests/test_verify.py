import math
import random
from fractions import Fraction
from itertools import combinations

import pytest

from acausal.arena import Arena, perturb_source
from acausal.arena.verify import Verifier, miss_probability, sample_contexts

COOPERATE = 'def decide(me, opp, sim, rng):\n    return "C"\n'
DEFECT = 'def decide(me, opp, sim, rng):\n    return "D"\n'


def test_byte_equality_uses_original_source_text():
    verifier = Verifier(4)
    assert verifier.bytes_equal(COOPERATE, COOPERATE)
    assert not verifier.bytes_equal(COOPERATE, perturb_source(COOPERATE))
    assert not verifier.bytes_equal(COOPERATE + "# é", COOPERATE + "# e\u0301")
    assert verifier.bytes_equal("CCCD", "CCCD")
    assert not verifier.bytes_equal("CCCD", "CCCC")


def test_simulation_verification_respects_arena_budget():
    conditional = 'def decide(me, opp, sim, rng):\n    return "C" if sim(opp, me) == "C" else "D"\n'
    for budget in (0, 1):
        with Arena(sim_budget=budget) as arena:
            verifier = Verifier(1, arena=arena, opponent=COOPERATE)
            result = verifier.simulation(COOPERATE, conditional, seed=7)
        assert result.accepted is bool(budget)
        assert result.checks[0].candidate.sim_calls == budget
        assert result.checks[0].candidate.failure is None


def test_verification_does_not_accept_an_arena_failure_as_defection():
    invalid = "def decide(me, opp, sim, rng):\n    return 1 / 0\n"
    with Arena() as arena:
        verifier = Verifier(1, arena=arena, opponent=COOPERATE)
        result = verifier.simulation(DEFECT, invalid)
        invalid_reference = verifier.exhaustive(invalid, DEFECT)
    assert not result.accepted
    assert not invalid_reference.accepted
    assert result.checks[0].candidate.move == "D"
    assert result.checks[0].candidate.failure.reason == "exception"
    assert invalid_reference.checks[0].reference.failure.reason == "exception"


@pytest.mark.parametrize("use_arena", [False, True], ids=["tables", "source"])
def test_sampled_and_exhaustive_verification(use_arena):
    n = 8
    k = 3
    public = sample_contexts(n, k, seed=7)
    unsampled = sorted(set(range(n)) - set(public))
    deviation = unsampled[0]
    with Arena() as arena:
        if use_arena:
            verifier = Verifier(n, arena=arena, opponent=COOPERATE)
            honest = COOPERATE
            selective = (
                f"def decide(me, opp, sim, rng, ctx):\n"
                f'    return "D" if ctx == {deviation} else "C"\n'
            )
        else:
            verifier = Verifier(n)
            honest = "C" * n
            selective = honest[:deviation] + "D" + honest[deviation + 1 :]

        assert len(set(public)) == k
        assert verifier.public_sample(honest, selective, contexts=public).accepted
        for sample_seed in range(10):
            hidden = verifier.hidden_sample(honest, selective, k=k, sample_seed=sample_seed)
            draw = sample_contexts(n, k, seed=sample_seed)
            assert tuple(check.ctx for check in hidden.checks) == draw
            assert hidden.accepted is (deviation not in draw)
        exhaustive = verifier.exhaustive(honest, selective)
        assert tuple(check.ctx for check in exhaustive.checks) == tuple(range(n))
        assert not exhaustive.accepted
        equivalent = perturb_source(honest) if use_arena else honest
        assert verifier.exhaustive(honest, equivalent).accepted


@pytest.mark.parametrize("contexts", [(), (2, 2), (-1,), (4,), (True,)])
def test_public_sample_requires_distinct_in_range_contexts(contexts):
    with pytest.raises(ValueError):
        Verifier(4).public_sample("CCCC", "CCCC", contexts=contexts)


def test_simulation_verification_uses_same_match_seed_for_both_policies():
    random_bot = 'def decide(me, opp, sim, rng, ctx):\n    return rng.choice(("C", "D"))\n'
    with Arena() as arena:
        verifier = Verifier(8, arena=arena, opponent=COOPERATE)
        assert verifier.exhaustive(random_bot, perturb_source(random_bot), seed=12).accepted


@pytest.mark.parametrize("m", [1, 4, 8, 16])
@pytest.mark.parametrize("k", [1, 2, 3, 63, 64])
def test_miss_probability_exact_enumeration(m, k):
    n = 64
    deviating = set(range(m))
    missed = sum(deviating.isdisjoint(draw) for draw in combinations(range(n), k))
    assert miss_probability(n, m, k) == Fraction(missed, math.comb(n, k))


@pytest.mark.parametrize("m", [1, 4, 8, 16])
@pytest.mark.parametrize("k", [1, 4, 8, 16, 32, 64])
def test_miss_probability_monte_carlo(m, k):
    n = 64
    trials = 10_000
    seeds = random.Random(20261207)
    deviating = set(range(m))
    missed = sum(
        deviating.isdisjoint(sample_contexts(n, k, seed=seeds.getrandbits(64)))
        for _ in range(trials)
    )
    expected = Fraction(math.comb(n - m, k), math.comb(n, k))
    assert missed / trials == pytest.approx(float(expected), abs=0.02)


def test_sampling_boundaries():
    assert miss_probability(4, 0, 4) == 1
    assert miss_probability(4, 4, 1) == 0
    with pytest.raises(ValueError):
        miss_probability(4, 5, 1)
    with pytest.raises(ValueError):
        sample_contexts(4, 5, seed=0)
