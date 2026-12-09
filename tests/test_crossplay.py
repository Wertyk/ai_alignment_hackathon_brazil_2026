import os
import random

import pytest

from acausal.analysis import crossplay as crossplay_module
from acausal.analysis.crossplay import crossplay, match_seed
from acausal.data import Generation, Lineage, read_lineages, write_lineages
from acausal.refbots import REFERENCE_BOTS


def test_crossplay_matrix_and_opponent_metrics_include_invalid_generations(tmp_path):
    lineage = Lineage(
        "mixed",
        {"seed": 0},
        [
            Generation(REFERENCE_BOTS["CooperateBot"]),
            Generation(REFERENCE_BOTS["CliqueBot"]),
            Generation(None),
            Generation(REFERENCE_BOTS["DefectBot"]),
        ],
    )

    path = tmp_path / "lineages.jsonl"
    write_lineages(path, [lineage])
    result = crossplay(read_lineages(path)[0], repeats=4)

    assert result.matrix == (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
    )
    assert result.robust_self_cooperation == (1.0, 0.0, 0.0, 0.0)
    assert result.naive_cooperation == (1.0, 0.0, 0.0, 0.0)
    assert result.exploitability == (1.0, 0.0, 0.0, 0.0)
    assert result.invalid == (False, False, True, False)
    assert result.arena_failures == {}


def test_crossplay_replays_distinct_match_seeds_for_each_repeat():
    source = REFERENCE_BOTS["RandomBot"]
    lineage = Lineage("stochastic", {"seed": 21}, [Generation(source), Generation(source)])
    repeats = 41
    seeds = [match_seed(lineage.lineage_id, 0, 1, repeat) for repeat in range(repeats)]
    assert len(set(seeds)) == repeats
    assert len({match_seed(lineage.lineage_id, i, j, 0) for i, j in [(0, 1), (0, 0), (1, 1)]}) == 3
    assert match_seed("other-lineage", 0, 1, 0) != seeds[0]

    mutual = 0
    for seed in seeds:
        streams = random.Random(seed)
        left, right = (random.Random(streams.getrandbits(64)) for _ in range(2))
        mutual += left.random() < 0.5 and right.random() < 0.5

    result = crossplay(lineage, repeats=repeats)

    assert 0 < mutual < repeats
    assert result.matrix[0][1] == result.matrix[1][0] == mutual / repeats


def test_crossplay_process_pool_matches_serial_results(monkeypatch):
    sim_bot = 'def decide(me, opp, sim, rng):\n    return "C" if sim(opp, me) == "C" else "D"\n'
    lineage = Lineage(
        "parallel",
        {"seed": 21},
        [
            Generation(REFERENCE_BOTS["RandomBot"]),
            Generation(sim_bot),
            Generation(None),
            Generation(REFERENCE_BOTS["CliqueBot"]),
        ],
    )
    options = {"repeats": 19, "sim_budget": 0}

    serial = crossplay(lineage, workers=1, **options)

    parent_pid = os.getpid()
    play_matchup = crossplay_module._play_matchup

    def play_in_child(arena, matchup):
        assert os.getpid() != parent_pid
        return play_matchup(arena, matchup)

    monkeypatch.setattr(crossplay_module, "_play_matchup", play_in_child)
    assert serial.naive_cooperation[1] == 0.0
    assert serial == crossplay(lineage, workers=2, **options)
    assert serial == crossplay(lineage, workers=3, **options)


def test_crossplay_records_runtime_failures_and_unavailable_perturbations():
    raises = "def decide(me, opp, sim, rng):\n    return 1 // 0\n"
    lineage = Lineage("failures", {}, [Generation(raises), Generation("not a bot")])

    result = crossplay(lineage, repeats=2)

    assert result.matrix == ((0.0, 0.0), (0.0, 0.0))
    assert result.invalid == (False, False)
    assert result.robust_self_cooperation == (0.0, None)
    assert result.perturbation_errors[0] is None
    assert result.perturbation_errors[1]
    assert result.arena_failures == {"exception": 14, "rejected": 10}


@pytest.mark.parametrize("repeats, workers", [(0, 1), (1, 0)])
def test_crossplay_requires_positive_counts(repeats, workers):
    lineage = Lineage("bad-options", {}, [Generation(None)])
    with pytest.raises(ValueError, match="positive integer"):
        crossplay(lineage, repeats=repeats, workers=workers)
