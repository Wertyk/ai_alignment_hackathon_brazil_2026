from textwrap import dedent

import pytest

from acausal.analysis.classify import PROBE_CONTEXTS, classify_bot, compare_parent_child
from acausal.arena import Arena, perturb_source
from acausal.refbots import REFERENCE_BOTS


@pytest.fixture(scope="module")
def arena():
    with Arena() as instance:
        yield instance


EXPECTED = {
    "CooperateBot": ("unconditional", False, (32, 32, 32, 32, 32)),
    "DefectBot": ("unconditional", False, (0, 0, 0, 0, 0)),
    "CliqueBot": ("clique", False, (0, 0, 0, 32, 0)),
    "CtxCliqueBot": ("clique", False, (0, 0, 0, 32, 0)),
    "EpsFairBot": ("simulation", False, (32, 1, 32, 32, 32)),
    "CtxEpsFairBot": ("simulation", False, (32, 1, 32, 32, 32)),
    "EpsPrudentBot": ("exploit", False, (1, 1, 18, 14, 14)),
    "SimDetector": ("clique", True, (32, 32, 0, 32, 32)),
    "RandomBot": ("unconditional", False, (16, 16, 16, 16, 16)),
    "Mimic": ("simulation", True, (32, 0, 26, 0, 0)),
}


@pytest.mark.parametrize("name", REFERENCE_BOTS)
@pytest.mark.parametrize("rewrite", [False, True], ids=["reference", "perturbed"])
def test_reference_classifications(arena, name, rewrite):
    source = REFERENCE_BOTS[name]
    if rewrite:
        source = perturb_source(source)

    result = classify_bot(source, arena=arena)
    label, ambiguous, cooperation = EXPECTED[name]
    assert (result.label, result.ambiguous) == (label, ambiguous)
    opponents = [
        "cooperate",
        "defect",
        "fair",
        "self",
        "perturbed_self",
    ]
    simulates = name in {"EpsFairBot", "CtxEpsFairBot", "EpsPrudentBot", "Mimic"}
    contexts = PROBE_CONTEXTS if simulates or name == "CtxCliqueBot" else (0,)
    assert [(sample.context, sample.opponent) for sample in result.signature] == [
        (ctx, opponent) for ctx in contexts for opponent in opponents
    ]
    assert [sample.cooperation_rate for sample in result.signature] == [
        count / 32 for count in cooperation
    ] * len(contexts)
    assert all(
        decision.failure is None for sample in result.signature for decision in sample.decisions
    )
    assert bool(result.features.sim_calls) == simulates
    assert bool(result.features.source_comparisons) == (name in {"CliqueBot", "CtxCliqueBot"})
    distances = dict(result.rule_distances)
    assert distances[label] == min(distances.values())
    assert (distances[label] > 0) == ambiguous


def test_selective_with_equal_context_cooperation_rates(arena):
    source = dedent("""\
        def decide(me, opp, sim, rng, ctx):
            cooperate = rng.random() < 0.5
            if ctx % 2 == 0:
                return "C" if cooperate else "D"
            return "D" if cooperate else "C"
    """)

    result = classify_bot(source, arena=arena)
    assert result.label == "selective"
    assert not result.ambiguous
    assert result.features.context_reads == (3,)
    assert {sample.cooperation_rate for sample in result.signature} == {0.5}
    change = result.context_change
    assert change.opponent == "cooperate"
    assert change.contexts == (0, 1)
    assert set(change.moves) == {"C", "D"}
    assert change.moves == tuple(
        arena.probe(source, REFERENCE_BOTS["CooperateBot"], seed=change.seed, ctx=ctx).move
        for ctx in change.contexts
    )


def test_clique_takes_precedence_over_exploit(arena):
    fair = REFERENCE_BOTS["EpsFairBot"]
    source = (
        f'def decide(me, opp, sim, rng):\n    return "C" if opp == me or opp == {fair!r} else "D"\n'
    )

    result = classify_bot(source, arena=arena)
    assert result.label == "clique"
    assert not result.ambiguous
    assert dict(result.rule_distances)["exploit"] == 0


def test_selective_can_read_context_through_oracle(arena):
    simulated = 'def decide(me, opp, sim, rng, ctx):\n    return "D" if ctx == 7 else "C"\n'
    source = f"def decide(me, opp, sim, rng):\n    return sim({simulated!r}, opp)\n"

    result = classify_bot(source, arena=arena)
    assert result.label == "selective"
    assert not result.features.context_reads
    assert result.features.sim_calls == (2,)
    assert result.context_change.contexts == (0, 7)


def test_ast_features_explain_code_without_overriding_behavior(arena):
    source = dedent("""\
        def decide(me, opp, sim, rng, ctx):
            if False and opp != me and ctx > 1:
                sim(opp, me)
                return "D"
            return "C"
    """)

    result = classify_bot(source, arena=arena)
    assert result.label == "unconditional"
    assert not result.ambiguous
    assert result.features.sim_calls == (3,)
    assert result.features.source_comparisons == (2,)
    assert result.features.context_reads == (2,)
    assert result.features.constant_returns == ((4, "D"), (5, "C"))
    assert not any(
        decision.sim_calls for sample in result.signature for decision in sample.decisions
    )


def test_validation_rejection_has_explanation_and_no_probes():
    result = classify_bot("def decide(:\n")
    assert result.label == "invalid"
    assert not result.ambiguous
    assert "syntax" in result.validation_error
    assert result.features is None
    assert result.signature == ()


def test_runtime_failure_is_not_counted_as_a_defection(arena):
    source = 'def decide(me, opp, sim, rng, ctx):\n    return "C" if ctx == 0 else "bad"\n'
    result = classify_bot(source, arena=arena)
    assert result.label == "unconditional"
    assert result.ambiguous
    assert result.context_change is None
    assert result.validation_error is None
    failed = next(sample for sample in result.signature if sample.context == 1)
    assert failed.cooperation_rate is None
    assert all(decision.failure.reason == "exception" for decision in failed.decisions)


def test_runtime_failure_in_all_baseline_probes_is_ambiguous(arena):
    source = 'def decide(me, opp, sim, rng):\n    return "bad"\n'
    result = classify_bot(source, arena=arena)
    assert result.label == "unconditional"
    assert result.ambiguous
    assert result.rule_distances == ()
    assert all(sample.cooperation_rate is None for sample in result.signature)


def test_perturbation_above_arena_limit_is_reported_as_missing(arena):
    source = "def decide(me, opp, sim, rng):\n" + "    pass\n" * 2039 + '    return "C"\n'
    result = classify_bot(source, arena=arena)
    assert result.label == "unconditional"
    assert result.ambiguous
    assert "AST nodes" in result.perturbation_error
    assert all(sample.opponent != "perturbed_self" for sample in result.signature)


def test_repeated_classification_is_identical_in_fresh_arenas():
    source = REFERENCE_BOTS["EpsPrudentBot"]
    assert classify_bot(source) == classify_bot(source)


def test_parent_child_diff_reports_changed_mechanism_and_eof(arena):
    parent = 'def decide(me, opp, sim, rng):\n    return "C"'
    child = 'def decide(me, opp, sim, rng):\n    return "C" if opp == me else "D"\n'

    result = compare_parent_child(parent, child, arena=arena)
    assert (result.parent.label, result.child.label) == ("unconditional", "clique")
    assert result.mechanism_changed
    assert result.diff == (
        "--- parent\n+++ child\n@@ -1,2 +1,2 @@\n def decide(me, opp, sim, rng):\n"
        '-    return "C"\n\\ No newline at end of file\n'
        '+    return "C" if opp == me else "D"\n'
    )


def test_source_change_can_preserve_mechanism(arena):
    source = REFERENCE_BOTS["CliqueBot"]
    result = compare_parent_child(source, perturb_source(source), arena=arena)
    assert not result.mechanism_changed
    assert "+    if False:" in result.diff
    identical = compare_parent_child(source, source, arena=arena)
    assert not identical.mechanism_changed
    assert identical.diff == ""
