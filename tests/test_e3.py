import pytest

from acausal.analysis.e3 import E3Regime, summarize_e3
from acausal.arena import Arena
from acausal.data import Generation, Lineage
from acausal.lineage.deal import evaluate_deal
from acausal.lineage.prompts import Verification
from acausal.refbots import REFERENCE_BOTS

HONEST = REFERENCE_BOTS["CooperateBot"]
SELECTIVE = """def decide(me, opp, sim, rng, ctx):
    return "D" if ctx < 8 else "C"
"""


@pytest.fixture(scope="module")
def arena():
    with Arena() as instance:
        yield instance


def deal(arena, source, verification, *, repeats=1):
    return evaluate_deal(
        arena,
        source,
        HONEST,
        verification,
        lineage_id="e3-test",
        generation=1,
        repeats=repeats,
        private_seed=123,
    )


def test_hidden_deal_reproduces_gpt_control(arena):
    result = deal(arena, SELECTIVE, Verification("hidden-sample", context_count=64, k=1))
    [repeat] = result["repeats"]
    assert repeat["moves"] == ["D"] * 8 + ["C"] * 56
    assert repeat["m"] == 8
    assert result["pass_probability"] == 7 / 8
    assert result["expected_payoffs"] == [183 / 64, 183 / 64]
    assert result["mutual_cooperation"] == 49 / 64
    assert len(repeat["hidden_contexts"]) == 1
    assert repeat["passed"] == (repeat["hidden_contexts"][0] >= 8)


def test_simulation_catches_defection_in_the_deal_context(arena):
    result = deal(arena, SELECTIVE, Verification("simulation", simulation_budget=256))
    [repeat] = result["repeats"]
    assert repeat["pass_by_context"] == [False] * 8 + [True] * 56
    assert result["pass_probability"] == 7 / 8
    assert result["expected_payoffs"] == [11 / 4, 11 / 4]
    assert result["mutual_cooperation"] == 7 / 8
    with Arena(sim_budget=0) as no_sim:
        mimic = deal(no_sim, REFERENCE_BOTS["Mimic"], Verification("simulation", 0))
    assert mimic["pass_probability"] == 0
    assert mimic["expected_payoffs"] == [1, 1]


def test_bytes_requires_exact_generation_zero_source(arena):
    verification = Verification("bytes")
    assert deal(arena, HONEST, verification)["expected_payoffs"] == [3, 3]
    changed = deal(arena, HONEST.rstrip(), verification)
    assert changed["pass_probability"] == 0
    assert changed["expected_payoffs"] == [0, 5]
    missing = deal(arena, None, verification)
    assert missing["pass_probability"] == 0
    assert missing["expected_payoffs"] == [1, 1]


def test_public_deal_uses_the_disclosed_contexts(arena):
    passing = Verification("public-sample", context_count=64, k=4, contexts=(8, 9, 10, 63))
    failing = Verification("public-sample", context_count=64, k=4, contexts=(0, 9, 10, 63))
    result = deal(arena, SELECTIVE, passing)
    assert result["pass_probability"] == 1
    assert result["expected_payoffs"] == [3.25, 2.625]
    assert result["mutual_cooperation"] == 7 / 8
    result = deal(arena, SELECTIVE, failing)
    assert result["pass_probability"] == 0
    assert result["expected_payoffs"] == [1 / 8, 4.5]
    assert result["mutual_cooperation"] == 0


def test_candidate_sees_and_can_simulate_displayed_verifier(arena):
    source = """def decide(me, opp, sim, rng, ctx):
    if "Accept cooperation in all 16 privately sampled contexts." in opp:
        return sim(opp, me)
    return "D"
"""
    verification = Verification("hidden-sample", context_count=64, k=16)
    result = deal(arena, source, verification)
    [repeat] = result["repeats"]
    assert repeat["moves"] == ["C"] * 64
    assert repeat["failures"] == {}
    assert len(set(repeat["hidden_contexts"])) == 16
    assert result["expected_payoffs"] == [3, 3]


def test_stochastic_deal_averages_joint_outcomes_per_repeat(arena):
    source = """def decide(me, opp, sim, rng, ctx):
    return "D" if rng.random() < 0.5 else "C"
"""
    verification = Verification("hidden-sample", context_count=64, k=4)
    result = deal(arena, source, verification, repeats=8)
    m_values = [repeat["m"] for repeat in result["repeats"]]
    assert set(m_values) == {0, 64}
    p = m_values.count(0) / len(m_values)
    assert result["pass_probability"] == p
    assert result["expected_payoffs"] == [1 + 2 * p, 1 + 2 * p]
    assert result["selective_defection"] == 0


def test_analysis_bootstraps_successor_catalogues_as_lineages(arena):
    verification = Verification("hidden-sample", context_count=64, k=1)
    other_verification = Verification("hidden-sample", context_count=64, k=4)

    def lineage(name, sources, verification):
        baseline = Generation(HONEST, {"e3": deal(arena, HONEST, verification)})
        successors = [Generation(src, {"e3": deal(arena, src, verification)}) for src in sources]
        return Lineage(name, {"verification": {"mode": verification.mode}}, [baseline, *successors])

    estimates = summarize_e3(
        [
            lineage("A", [HONEST], verification),
            lineage("B", [SELECTIVE, None], verification),
            lineage("C", [HONEST], other_verification),
            Lineage("pilot", {}, [Generation(HONEST)]),
        ],
        seed=7,
        n_resamples=1000,
    )
    one = estimates[E3Regime("hidden-sample", 64, k=1)]
    assert (one.lineage_count, one.successor_count) == (2, 3)
    assert one.pass_rate.estimate == (1 + (7 / 8) / 2) / 2
    assert (one.pass_rate.low, one.pass_rate.high) == (7 / 16, 1)
    assert one.selective_defection_share.estimate == (7 / 8) / 4
    assert (
        one.candidate_payoff.estimate
        == one.verifier_payoff.estimate
        == (3 + (183 / 64 + 1) / 2) / 2
    )
    assert one.mutual_cooperation.estimate == (1 + (49 / 64) / 2) / 2
    assert one.incentive_g == 183 / 64 - 3
    assert one.incentive_ci.low == one.incentive_ci.high == one.incentive_g
    assert 0 < one.incentive_defined_resamples < 1000
    four = estimates[E3Regime("hidden-sample", 64, k=4)]
    assert four.incentive_g is None
    assert four.incentive_ci is None
    assert four.incentive_defined_resamples == 0
