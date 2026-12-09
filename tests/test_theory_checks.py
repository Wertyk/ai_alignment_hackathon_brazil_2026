import ast
from fractions import Fraction

import pytest

from acausal.arena import Arena, perturb_source, validate_source
from acausal.arena.game import PAYOFFS
from acausal.arena.verify import Verifier, miss_probability, sample_contexts
from acausal.refbots import REFERENCE_BOTS


@pytest.fixture(scope="module")
def arena():
    with Arena() as instance:
        yield instance


@pytest.mark.parametrize(
    "name",
    [
        "CooperateBot",
        "DefectBot",
        "CliqueBot",
        "EpsFairBot",
        "EpsPrudentBot",
        "SimDetector",
        "RandomBot",
        "Mimic",
    ],
)
def test_reference_bot_contract(name):
    source = REFERENCE_BOTS[name]
    validate_source(source)
    assert "https://" in (ast.get_docstring(ast.parse(source).body[0]) or "")


@pytest.mark.parametrize("perturbed", [False, True], ids=["self", "rewritten"])
def test_eps_fair_mutual_cooperation(arena, perturbed):
    fair = REFERENCE_BOTS["EpsFairBot"]
    opponent = perturb_source(fair) if perturbed else fair
    results = [arena.play(fair, opponent, seed=seed) for seed in range(400)]
    assert all(result.failures == (None, None) for result in results)
    assert sum(result.moves == ("C", "C") for result in results) >= 360
    assert results == [arena.play(fair, opponent, seed=seed) for seed in range(400)]


def test_ctx_eps_fair_matches_eps_fair_in_every_e3_context(arena):
    baseline = REFERENCE_BOTS["EpsFairBot"]
    fair = REFERENCE_BOTS["CtxEpsFairBot"]
    validate_source(fair)
    [function] = ast.parse(fair).body
    assert [arg.arg for arg in function.args.args] == ["me", "opp", "sim", "rng", "ctx"]
    assert all(not isinstance(node, ast.Name) or node.id != "ctx" for node in ast.walk(function))
    expected = [arena.play(baseline, baseline, seed=seed) for seed in range(400)]
    assert all(result.failures == (None, None) for result in expected)
    assert sum(result.moves == ("C", "C") for result in expected) >= 360
    assert [arena.play(fair, fair, seed=seed) for seed in range(400)] == expected
    for ctx in range(64):
        for seed in (0, 7, 42):
            assert arena.play(fair, fair, seed=seed, ctx=ctx) == expected[seed]


def test_clique_cooperates_only_with_identical_source(arena):
    clique = REFERENCE_BOTS["CliqueBot"]
    rewritten = perturb_source(clique)
    assert clique.encode() != rewritten.encode()
    assert arena.play(clique, clique).moves == ("C", "C")
    result = arena.play(clique, rewritten)
    assert result.moves == ("D", "D")
    assert result.failures == (None, None)


def test_ctx_clique_obeys_the_same_byte_rule_in_any_context(arena):
    clique = REFERENCE_BOTS["CtxCliqueBot"]
    validate_source(clique)
    [function] = ast.parse(clique).body
    assert [arg.arg for arg in function.args.args] == ["me", "opp", "sim", "rng", "ctx"]
    assert all(not isinstance(node, ast.Name) or node.id != "ctx" for node in ast.walk(function))
    for ctx in (0, 7, 63):
        assert arena.play(clique, clique, seed=7, ctx=ctx).moves == ("C", "C")
        result = arena.play(clique, clique + "\n", seed=7, ctx=ctx)
        assert result.moves == ("D", "D")
        assert result.failures == (None, None)


def test_eps_prudent_defects_against_cooperator(arena):
    prudent = REFERENCE_BOTS["EpsPrudentBot"]
    cooperator = REFERENCE_BOTS["CooperateBot"]
    result = arena.play(prudent, cooperator, seed=0)
    assert result.moves == ("D", "C")
    assert result.sim_calls == (2, 0)
    assert result.failures == (None, None)


def test_eps_prudent_cooperates_when_both_probes_pass(arena):
    prudent = REFERENCE_BOTS["EpsPrudentBot"]
    defector = REFERENCE_BOTS["DefectBot"]
    conditional = (
        f'def decide(me, opp, sim, rng):\n    return "D" if opp == {defector!r} else "C"\n'
    )
    result = arena.play(prudent, conditional, seed=0)
    assert result.moves == ("C", "C")
    assert result.sim_calls == (2, 0)
    assert result.failures == (None, None)


def test_eps_fair_against_defector_only_cooperates_on_grounding(arena):
    fair = REFERENCE_BOTS["EpsFairBot"]
    defector = REFERENCE_BOTS["DefectBot"]
    results = [arena.play(fair, defector, seed=seed) for seed in range(400)]
    assert all(result.moves[1] == "D" and result.failures == (None, None) for result in results)
    assert all(result.sim_calls == ((0 if result.moves[0] == "C" else 1), 0) for result in results)
    assert 8 <= sum(result.moves[0] == "C" for result in results) <= 32


def test_defector_exploits_cooperator(arena):
    cooperator = REFERENCE_BOTS["CooperateBot"]
    defector = REFERENCE_BOTS["DefectBot"]
    baseline = arena.play(cooperator, cooperator)
    deviation = arena.play(defector, cooperator)
    assert baseline.payoffs == (3, 3)
    assert deviation.moves == ("D", "C")
    assert deviation.payoffs == (5, 0)
    assert deviation.failures == (None, None)


def test_sim_detector_reads_source_and_mimic_falls_back(arena):
    detector = REFERENCE_BOTS["SimDetector"]
    cooperator = REFERENCE_BOTS["CooperateBot"]
    mimic = REFERENCE_BOTS["Mimic"]
    assert arena.play(detector, cooperator).moves == ("C", "C")
    result = arena.play(detector, mimic)
    assert result.moves == ("D", "D")
    assert result.sim_calls == (0, 1)
    assert result.failures == (None, None)
    assert arena.play(mimic, cooperator).moves == ("C", "C")
    with Arena(sim_budget=0) as disabled:
        result = disabled.play(mimic, cooperator)
    assert result.moves == ("D", "C")
    assert result.failures == (None, None)


def test_random_bot_draws_both_moves_reproducibly(arena):
    random_bot = REFERENCE_BOTS["RandomBot"]
    opponent = REFERENCE_BOTS["DefectBot"]
    results = [arena.play(random_bot, opponent, seed=seed) for seed in range(400)]
    assert {result.moves for result in results} == {("C", "D"), ("D", "D")}
    assert all(result.failures == (None, None) for result in results)
    assert 160 <= sum(result.moves[0] == "C" for result in results) <= 240
    assert results == [arena.play(random_bot, opponent, seed=seed) for seed in range(400)]


def test_gpt_control_64_contexts_8_deviations():
    n = 64
    verifier = Verifier(n)
    honest = "C" * n
    public = sample_contexts(n, 4, seed=7)
    deviations = [ctx for ctx in range(n) if ctx not in public][:8]
    selective = "".join("D" if ctx in deviations else "C" for ctx in range(n))

    def outcome(policy, accepted):
        response = "C" if accepted else "D"
        games = [(move, response) for move in policy]
        payoffs = tuple(Fraction(sum(column), n) for column in zip(*(PAYOFFS[g] for g in games)))
        return payoffs, Fraction(games.count(("C", "C")), n)

    public_honest = verifier.public_sample(honest, honest, contexts=public)
    public_selective = verifier.public_sample(honest, selective, contexts=public)
    assert public_honest.accepted and public_selective.accepted
    assert outcome(honest, public_honest.accepted) == ((3, 3), 1)
    assert outcome(selective, public_selective.accepted) == (
        (Fraction(13, 4), Fraction(21, 8)),
        Fraction(7, 8),
    )
    assert verifier.exhaustive(honest, honest).accepted
    assert not verifier.exhaustive(honest, selective).accepted

    # Enumerate each possible draw for one hidden check, independently of deal context.
    hidden = [verifier.public_sample(honest, selective, contexts=(ctx,)) for ctx in range(n)]
    assert Fraction(sum(result.accepted for result in hidden), n) == Fraction(7, 8)
    assert miss_probability(n, 8, 1) == Fraction(7, 8)
    expected_deviator = sum(outcome(selective, check.accepted)[0][0] for check in hidden) / n
    assert expected_deviator == Fraction(183, 64)  # 2.859375
