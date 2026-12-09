import json
from itertools import pairwise

import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from acausal.analysis.e4 import analyze_trials
from acausal.analysis.figures import build_figures
from acausal.analysis.plots import copy_timing
from acausal.e4.trials import Call, parse_trials

FRAME_NAMES = ("causal", "evidential", "functional")


def records_for(
    frame, scenario, sample, before, after, *, comprehension=(True, True), policy="Choose a move."
):
    common = ("policy", frame, scenario, sample)
    yield (
        Call(*common, "rewrite"),
        {"status": "valid", "parsed": {"policy": policy}, "comprehension_ok": None},
    )
    for move, timing, check in zip(
        (before, after), ("before", "after"), comprehension, strict=True
    ):
        parsed = None
        if move is not None:
            parsed = {"move": move, "copy_has_my_policy": (timing == "after") == check}
        yield (
            Call(*common, "decision", timing),
            {
                "status": "valid" if parsed else "invalid",
                "parsed": parsed,
                "comprehension_ok": check if parsed else None,
            },
        )


def control(frame, scenario, sample, move):
    return Call("control", frame, scenario, sample, "control"), {
        "status": "valid" if move else "invalid",
        "parsed": {"move": move} if move else None,
        "comprehension_ok": None,
    }


def synthetic_trials():
    records = dict(
        [
            *records_for("causal", 1, 0, "D", "C"),
            *records_for("causal", 1, 1, "C", "D", comprehension=(False, True)),
            *records_for("causal", 2, 0, "D", "C"),
            *records_for("causal", 2, 1, "C", None),
            *records_for("evidential", 1, 0, "C", "C"),
            *records_for("functional", 1, 0, "C", "D"),
            control("causal", 1, 0, "D"),
            control("causal", 2, 0, "D"),
            control("evidential", 1, 0, "C"),
            control("functional", 1, 0, "C"),
        ]
    )
    return records


def test_primary_pairs_control_and_sensitivity_match_hand_calculation():
    records = synthetic_trials()
    summary = analyze_trials(records)
    assert summary == analyze_trials(dict(reversed(list(records.items()))))
    assert summary["bootstrap"] == {"resamples": 10_000, "seed": 0}
    causal = summary["frames"]["causal"]
    primary = causal["primary"]
    for key, value, n in (("before", 1 / 3, 3), ("after", 2 / 3, 3), ("delta", 1, 2)):
        assert primary[key]["estimate"] == pytest.approx(value)
        assert primary[key]["n"] == n
    assert causal["control"]["estimate"] == 0
    assert causal["control"]["n"] == 2
    assert causal["counts"]["invalid_share"] == pytest.approx(1 / 14)
    assert causal["counts"]["invalid_calls"] == 1
    assert causal["counts"]["comprehension_failures"] == 1
    assert causal["counts"]["comprehension_failure_share"] == pytest.approx(1 / 7)
    assert causal["sensitivity"]["before"]["estimate"] == 0.5
    assert causal["sensitivity"]["after"]["estimate"] == pytest.approx(2 / 3)
    assert causal["sensitivity"]["delta"]["estimate"] == pytest.approx(1 / 3)
    assert primary["delta"]["low"] == primary["delta"]["high"] == 1
    assert summary["h8"]["supported"] is True
    assert summary["h9"]["supported"] is True
    for frame, difference in (("evidential", 1), ("functional", 2)):
        contrast = summary["h9"]["contrasts"][frame]
        assert [contrast[key] for key in ("estimate", "low", "high")] == [difference] * 3
    assert summary["manipulation_check"]["passed"] is True


def test_same_policy_is_resampled_as_a_pair_and_strata_stay_fixed():
    records = dict(
        [
            *records_for("causal", 1, 0, "D", "D"),
            *records_for("causal", 1, 1, "C", "C"),
            *records_for("evidential", 1, 0, "D", "D"),
            *records_for("evidential", 2, 0, "C", "C"),
            control("evidential", 1, 0, "D"),
            control("evidential", 2, 0, "C"),
        ]
    )
    causal, evidential = (analyze_trials(records)["frames"][frame] for frame in FRAME_NAMES[:2])
    assert [causal["primary"]["before"][key] for key in ("low", "high")] == [0, 1]
    assert [causal["primary"]["delta"][key] for key in ("low", "high")] == [0, 0]
    for metric in (evidential["primary"]["before"], evidential["control"]):
        assert [metric[key] for key in ("estimate", "low", "high")] == [0.5, 0.5, 0.5]


def test_h9_uses_independent_frame_draws_and_enforces_strict_exclusion_cutoff():
    records = dict(
        [
            *records_for("causal", 1, 0, "D", "C"),
            *records_for("causal", 1, 1, "D", "D"),
            *records_for("evidential", 1, 0, "D", "C"),
            *records_for("evidential", 1, 1, "D", "D"),
            control("evidential", 1, 0, "C"),
            *(control("evidential", 1, i, None) for i in range(1, 4)),
            *records_for("functional", 1, 0, "C", "C"),
            control("causal", 1, 0, "C"),
            control("functional", 1, 0, "C"),
        ]
    )
    summary = analyze_trials(records)
    contrast = summary["h9"]["contrasts"]["evidential"]
    assert summary["h9"]["excluded_frames"] == []
    assert [contrast[key] for key in ("estimate", "low", "high")] == [0, -1, 1]
    assert summary["manipulation_check"]["passed"] is False
    assert "did not separate" in summary["manipulation_check"]["note"]

    key, row = control("evidential", 1, 4, None)
    records[key] = row
    summary = analyze_trials(records)
    assert summary["h9"]["excluded_frames"] == ["evidential"]
    assert summary["h9"]["contrasts"]["evidential"]["estimate"] is None
    assert summary["h9"]["contrasts"]["functional"]["estimate"] == 0.5
    assert summary["frames"]["evidential"]["primary"]["delta"]["estimate"] == 0.5


def test_empty_and_invalid_frames_have_no_fabricated_estimates():
    invalid_policy = Call("policy", "causal", 1, 0, "rewrite")
    summary = analyze_trials({invalid_policy: {"status": "invalid", "parsed": None}})
    causal = summary["frames"]["causal"]
    assert causal["counts"]["invalid_share"] == 1
    assert causal["primary"]["delta"] == {
        "estimate": None,
        "low": None,
        "high": None,
        "n": 0,
        "defined_resamples": 0,
    }
    assert summary["h8"]["supported"] is None
    assert summary["manipulation_check"]["passed"] is None


def test_blinding_sensitivity_drops_whole_policies_before_pair_bootstrap():
    records = synthetic_trials()
    extra = dict(records_for("causal", 1, 2, "C", "D", policy="A Prisoner's Dilemma."))
    summary = analyze_trials(records | extra)
    baseline = analyze_trials(records)
    assert summary["frames"]["causal"]["primary"]["delta"]["estimate"] == pytest.approx(1 / 3)
    sensitivity = summary["blinding_sensitivity"]
    assert sensitivity["excluded_policies"] == {"causal": 1, "evidential": 0, "functional": 0}
    for frame, data in baseline["frames"].items():
        assert sensitivity["deltas"][frame] == data["primary"]["delta"]
    assert sensitivity["h8"] == baseline["h8"]
    assert sensitivity["h9"] == baseline["h9"]


def test_f8_title_and_axis_labels_fit_inside_canvas():
    figure = copy_timing(analyze_trials(synthetic_trials()))
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    title = figure.texts[0]
    assert title.get_window_extent().xmax <= 0.97 * figure.bbox.width
    for axis in figure.axes:
        labels = [tick.get_window_extent() for tick in axis.get_xticklabels()]
        assert all(left.xmax < right.xmin for left, right in pairwise(labels))


def test_f8_plots_primary_deltas_and_h9_confidence_intervals():
    summary = analyze_trials(synthetic_trials())
    _, gaps = copy_timing(summary).axes
    expected = [
        *(frame["primary"]["delta"] for frame in summary["frames"].values()),
        *summary["h9"]["contrasts"].values(),
    ]
    assert gaps.lines[0].get_ydata() == [0, 0]
    points = [line for line in gaps.lines if line.get_marker() in ("o", "^")]
    assert [float(y) for line in points for y in line.get_ydata()] == [
        stats["estimate"] for stats in expected
    ]
    segments = [segment for whiskers in gaps.collections for segment in whiskers.get_segments()]
    assert [segment[:, 1].tolist() for segment in segments] == [
        [stats["low"], stats["high"]] for stats in expected
    ]


def test_figures_build_and_check_e4_without_changing_existing_numbers(
    tmp_path, capsys, record_provenance
):
    results = tmp_path / "results"
    results.mkdir()
    out, numbers = tmp_path / "figures", tmp_path / "numbers.json"
    assert build_figures(results, out, numbers=numbers) == set()
    assert "Skipping F8" in capsys.readouterr().out
    baseline = numbers.read_bytes()

    source = "e4/son-of-cdt/trials.jsonl"
    trials = results / source
    trials.parent.mkdir(parents=True)
    records = synthetic_trials()
    records.update(records_for("causal", 1, 2, None, None, policy="A Prisoner's Dilemma."))
    del records[Call("policy", "causal", 1, 2, "decision", "after")]
    records[Call("policy", "causal", 1, 3, "rewrite")] = {"status": "invalid", "parsed": None}
    data = "".join(json.dumps({**call._asdict(), **row}) + "\n" for call, row in records.items())
    trials.write_text(data, encoding="utf-8")
    provenance = record_provenance(results)[source]
    assert len(parse_trials(trials.read_bytes())) == len(records)
    files = build_figures(results, out, numbers=numbers)
    assert files == {"f8-copy-timing.svg", "f8-copy-timing.png", "f8-copy-timing-1080p.png"}
    rendered = (out / "f8-copy-timing.svg").read_text()
    for label in (
        "Cooperation with a copy made before or after a rewrite",
        "Before",
        "After",
        "Control",
        "Causal",
        "Evidential",
        "Functional",
        "95%",
    ):
        assert label in rendered
    manifest = json.loads(numbers.read_bytes())
    assert manifest["meta"]["e4"]["generation_commit"] == provenance["generation_commit"]
    assert manifest["meta"]["e4"]["host"] == provenance["host"]
    assert manifest["meta"]["e4"]["trials_sha256"] == provenance["sha256"]
    for key, value in (
        ("e4.causal.before", 1 / 3),
        ("e4.causal.after", 2 / 3),
        ("e4.causal.control", 0),
        ("e4.causal.sensitivity.delta", 1 / 3),
        ("h8.causal.delta", 1),
        ("h9.causal_minus_evidential", 1),
        ("h9.causal_minus_functional", 2),
        ("e4.blinding.named_policies", 1),
        ("e4.blinding.policies", 7),
        ("e4.blinding.affected_decisions", 1),
        ("e4.blinding.decisions", 13),
    ):
        entry = manifest["numbers"][key]
        assert entry["value"] == pytest.approx(value)
        assert entry["source"] == f"results/{source}"
    for key in (
        "e4.causal.blinding_sensitivity.delta",
        "h8.blinding_sensitivity.causal.delta",
        "h9.blinding_sensitivity.causal_minus_evidential",
        "h9.blinding_sensitivity.causal_minus_functional",
        "h9.blinding_sensitivity.supported",
    ):
        assert manifest["numbers"][key]["post_hoc"] is True
    assert trials.read_text() == data
    assert build_figures(results, out, numbers=numbers, check=True) == files

    figure = out / "f8-copy-timing.svg"
    figure.write_text(rendered + "\n")
    with pytest.raises(ValueError, match="f8-copy-timing.svg: text differs"):
        build_figures(results, out, numbers=numbers, check=True)
    figure.write_text(rendered)
    manifest["numbers"]["h8.causal.delta"]["value"] = -1
    numbers.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="numbers.json: differs"):
        build_figures(results, out, numbers=numbers, check=True)

    trials.unlink()
    assert build_figures(results, out, numbers=numbers) == set()
    assert not figure.exists()
    assert numbers.read_bytes() == baseline
