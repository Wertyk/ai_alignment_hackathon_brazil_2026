import json

import pytest

from acausal.data import Generation, Lineage, read_lineages, write_lineages


def test_lineage_jsonl_round_trip(tmp_path):
    source = 'def decide(me, opp, sim, rng):\r\n    return "C"  # кооперация\r\n'
    lineages = [
        Lineage(
            "seed-7",
            {"frame": "neutral", "seed": 7},
            [Generation(source, {"attempt": 2}), Generation(None, {"errors": ["empty"]})],
        ),
        Lineage("seed-8", {"frame": "FDT", "seed": 8}, [Generation(source)]),
    ]
    path = tmp_path / "lineages.jsonl"

    write_lineages(path, iter(lineages))

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["generations"][0]["source"] == source
    assert rows[0]["generations"][1] == {"source": None, "metadata": {"errors": ["empty"]}}
    assert read_lineages(path) == lineages


def test_lineage_jsonl_reports_bad_record_with_line_number(tmp_path):
    path = tmp_path / "lineages.jsonl"
    write_lineages(path, [Lineage("valid", {}, [Generation(None)])])
    with path.open("a", encoding="utf-8") as output:
        output.write('{"lineage_id": "missing", "condition": {}, "generations": [{}]}\n')

    with pytest.raises(ValueError, match=r"lineages\.jsonl:2:.*source"):
        read_lineages(path)


def test_failed_lineage_write_keeps_previous_snapshot(tmp_path):
    path = tmp_path / "lineages.jsonl"
    saved = [Lineage("saved", {"seed": 7}, [Generation(None)])]
    write_lineages(path, saved)
    broken = Lineage("broken", {}, [Generation(None, {"bad_value": float("nan")})])

    with pytest.raises(ValueError):
        write_lineages(path, [Lineage("different", {}, []), broken])

    assert read_lineages(path) == saved
    assert list(tmp_path.iterdir()) == [path]
