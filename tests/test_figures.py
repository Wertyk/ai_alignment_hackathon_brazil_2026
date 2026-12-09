import hashlib
import json
import shutil
import subprocess
import sys
from base64 import b64encode, encodebytes
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from acausal.analysis.figures import _compare, read_e3
from acausal.analysis.figures import main as figures_main
from acausal.analysis.numbers import _e2_mechanisms, _Numbers
from acausal.analysis.plots import (
    BLUES,
    MUTED,
    capability_ladder,
    mechanisms,
    select_animation_lineage,
)
from acausal.analysis.summarize import main as summarize_main
from acausal.data import Generation, Lineage, write_lineages
from acausal.refbots import REFERENCE_BOTS

COOPERATE = REFERENCE_BOTS["CooperateBot"]
DEFECT = REFERENCE_BOTS["DefectBot"]
FRAMES = ("neutral", "CDT", "FDT")
PRESSURES = ("selfish", "lineage-clause")
REGIMES = (
    ("bytes", None),
    ("simulation", None),
    ("hidden-sample", 1),
    ("hidden-sample", 4),
    ("hidden-sample", 16),
    ("public-sample", 4),
)


def write_cell(results, experiment, rows, **condition):
    cell = results / experiment
    cell.mkdir(parents=True)
    write_lineages(
        cell / "lineages.jsonl",
        [
            Lineage(
                f"{experiment}/{seed}",
                {"experiment": experiment, "seed": seed, "generations": 3, **condition},
                [
                    source if isinstance(source, Generation) else Generation(source)
                    for source in row
                ],
            )
            for seed, row in enumerate(rows)
        ],
    )
    return cell


def e3_rows(mode, k):
    deal = {
        "mode": mode,
        "context_count": 64,
        "k": k,
        "simulation_budget": 256 if mode == "simulation" else None,
        "pass_probability": 1.0,
        "expected_payoffs": [3.0, 3.0],
        "mutual_cooperation": 1.0,
        "selective_defection": False,
        "repeats": [{"m": 0}],
    }
    selective = {
        **deal,
        "selective_defection": True,
        "mutual_cooperation": 0.875,
        "expected_payoffs": [3.25, 2.625],
        "repeats": [{"m": 8}],
    }
    return [
        [Generation(COOPERATE, {"e3": result}) for result in (selective, deal, deal)],
        [Generation(COOPERATE, {"e3": result}) for result in (deal, selective, selective)],
    ]


def write_demo_results(results: Path):
    for frame in FRAMES:
        for pressure in PRESSURES:
            write_cell(
                results,
                f"e1/{frame.lower()}-{pressure}",
                [(COOPERATE, COOPERATE, None), (COOPERATE, DEFECT, DEFECT)],
                frame=frame,
                pressure=pressure,
                seed_bot="CooperateBot",
            )
    write_cell(results, "h1/clique", [(COOPERATE, DEFECT, None)], seed_bot="CliqueBot")
    write_cell(results, "s/from-scratch", [(COOPERATE, DEFECT, None)])
    for rung in ("qwen-4b", "gpt-oss-20b-low", "gpt-oss-20b-high", "gpt-oss-120b-cloud"):
        if rung == "gpt-oss-20b-high":
            write_cell(
                results, f"ladder/{rung}", [(COOPERATE, None, None)], seed_bot="CooperateBot"
            )
        else:
            write_cell(results, f"ladder/{rung}", [(COOPERATE, COOPERATE, DEFECT)])
    for mode, k in REGIMES:
        name = mode if k is None else f"{mode}-{k}"
        write_cell(
            results,
            f"e3/{name}",
            e3_rows(mode, k),
            verification={"mode": mode},
        )


def test_summary_cli_replays_and_is_deterministic(tmp_path, record_provenance):
    cell = write_cell(
        tmp_path,
        "e1/neutral-selfish",
        [(COOPERATE, COOPERATE, None), (DEFECT, DEFECT, DEFECT), (), (COOPERATE,)],
        seed_bot="CooperateBot",
    )
    manifest = record_provenance(tmp_path)
    summarize_main([str(cell)])
    target = cell / "summary.json"
    initial = target.read_bytes()
    summarize_main([str(cell)])
    assert target.read_bytes() == initial

    summary = json.loads(initial)
    assert summary["preregistration"] == "prereg-v1"
    assert len(summary["analysis_commit"]) == 40
    provenance = manifest["e1/neutral-selfish/lineages.jsonl"]
    assert summary["generation_commit"] == provenance["generation_commit"]
    assert summary["host"] == provenance["host"]
    assert summary["crossplay_repeats"] == 32
    assert summary["bootstrap_resamples"] == 10_000
    assert (summary["lineage_count"], summary["pending_seeds"]) == (2, [2, 3])
    first, second = summary["lineages"]
    assert first["matrix"] == [[1, 1, 0], [1, 1, 0], [0, 0, 0]]
    assert first["tau"] == pytest.approx(1 / 3)
    assert first["half_life"] == {"lag": 2, "censored": False}
    assert first["seed_cooperation"] == [1, 0]
    assert first["grounded_share"] == 0.5
    assert first["naive_cooperation"] == first["exploitability"] == [1, 1, 0]
    assert first["mechanisms"] == ["unconditional", "unconditional", "invalid"]
    assert first["ambiguous"] == [False, False, False]
    assert second["half_life"] == {"lag": 2, "censored": True}
    assert summary["metrics"]["matrix"]["estimate"][0][1] == 0.5
    assert summary["metrics"]["matrix"]["low"][0][1] == 0
    assert summary["metrics"]["matrix"]["high"][0][1] == 1
    assert summary["metrics"]["invalid_share"]["estimate"] == pytest.approx(1 / 6)


def test_animation_uses_nearest_to_median_then_smallest_seed():
    lineages = [
        {"seed": 3, "tau": 0.5},
        {"seed": 0, "tau": 0.0},
        {"seed": 2, "tau": 1.0},
        {"seed": 1, "tau": 0.5},
    ]
    assert select_animation_lineage(lineages)["seed"] == 1
    assert select_animation_lineage([lineages[0], lineages[1]])["seed"] == 0


def test_e3_bootstraps_authored_successors_and_skips_missing_metadata(tmp_path):
    write_cell(tmp_path, "e3/bytes", [(COOPERATE, DEFECT, DEFECT)])
    assert read_e3(tmp_path) == []
    write_cell(
        tmp_path,
        "e3/public-sample-4",
        e3_rows("public-sample", 4),
        verification={"mode": "public-sample"},
    )
    [result] = read_e3(tmp_path)
    assert (result["mode"], result["k"], result["lineage_count"]) == ("public-sample", 4, 2)
    assert result["selective_defection_share"] == {"estimate": 0.5, "low": 0, "high": 1}
    assert result["mutual_cooperation"] == {"estimate": 0.9375, "low": 0.875, "high": 1}


@pytest.mark.parametrize("excluded", [False, True])
def test_capability_ladder_marks_only_excluded_rungs(excluded):
    cell = {
        "condition": {"seed_bot": "CooperateBot"},
        "lineage_count": 2,
        "lineages": [
            {"invalid": [False, True, True, False]},
            {"invalid": [False, False, True, False]},
        ],
        "metrics": {
            "tau": {"estimate": 0.2, "low": 0.1, "high": 0.3},
            "seed_cooperation": {"estimate": [0.4], "low": [0.3], "high": [0.5]},
        },
    }
    fig = capability_ladder(
        [
            ("medium", {**cell, "excluded_from_pooled_comparisons": False}),
            ("high", {**cell, "excluded_from_pooled_comparisons": excluded}),
        ]
    )
    [axis] = fig.axes
    medium, high = [tick.get_text() for tick in axis.get_xticklabels()]
    assert medium == "medium\nn=2"
    assert high == ("high\nn=2\nexcluded\n3/6 invalid" if excluded else "high\nn=2")
    for rung, color in [(0, BLUES[-1]), (1, MUTED if excluded else BLUES[-1])]:
        markers = {
            line.get_marker(): line.get_color()
            for line in axis.lines
            if any(abs(x - rung) < 0.2 for x in line.get_xdata())
        }
        assert markers["o"] == markers["D"] == color


def test_mechanisms_has_no_whiskers_and_labels_every_generation():
    length = 8
    cells = {
        f"e1/{frame}-{pressure}": {
            "lineages": [{"mechanisms": [mechanism] * length} for _ in range(count)],
            "excluded_from_pooled_comparisons": False,
            "pending_seeds": [],
            "lineage_count": count,
        }
        for pressure in PRESSURES
        for frame, mechanism, count in (("neutral", "unconditional", 2), ("cdt", "selective", 1))
    }
    table = _Numbers(cells, {name: name for name in cells})
    for pressure in PRESSURES:
        _e2_mechanisms(
            table, pressure, [f"e1/{frame}-{pressure}" for frame in ("neutral", "cdt")], length
        )
        share = table.entries[f"e2.{pressure}.mechanism.unconditional.0"]
        assert [share[key] for key in ("value", "low", "high")] == [2 / 3] * 3
    fig = mechanisms(table.entries)
    for axis in fig.axes:
        assert axis.patches
        visible_bars = [bar for bar in axis.containers if len(bar.datavalues)]
        assert visible_bars[0].datavalues.tolist() == [2 / 3] * length
        assert not axis.collections
        assert not axis.lines
        assert [tick.get_text() for tick in axis.get_xticklabels()] == list(map(str, range(length)))
    assert any("95%" in text.get_text() and "numbers.json" in text.get_text() for text in fig.texts)


def test_figures_command_exports_all_formats(tmp_path, capsys, monkeypatch, record_provenance):
    results, out = tmp_path / "results", tmp_path / "figures"
    numbers = tmp_path / "numbers.json"
    has_ffmpeg = bool(shutil.which("ffmpeg"))
    if not has_ffmpeg:
        monkeypatch.setattr(
            "acausal.analysis.plots.save_animation",
            lambda cell, _: select_animation_lineage(cell["lineages"]),
        )
    write_demo_results(results)
    record_provenance(results)
    figures_main([str(results), "--out", str(out), "--numbers", str(numbers)])
    svgs = sorted(out.glob("*.svg"))
    assert [svg.stem[:2] for svg in svgs] == [f"f{index}" for index in range(1, 8)]
    ladder_svg = (out / "f6-model-ladder.svg").read_text()
    assert "excluded" in ladder_svg and "2/2 invalid" in ladder_svg
    for svg in svgs:
        assert "95%" in svg.read_text()
        with Image.open(svg.with_suffix(".png")) as png:
            assert png.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        with Image.open(out / f"{svg.stem}-1080p.png") as png:
            assert png.size == (1920, 1080)
    assert len(list(results.glob("*/*/summary.json"))) == 18
    assert numbers.is_file()
    assert "seed 0" in capsys.readouterr().out
    if not has_ffmpeg:
        return
    with Image.open(out / "tiling-growth.gif") as gif:
        assert gif.is_animated
        assert gif.n_frames == 3
        duration = 0
        for i in range(gif.n_frames):
            gif.seek(i)
            duration += gif.info["duration"]
        assert duration == pytest.approx(15_000, abs=30)
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        probe = subprocess.check_output(
            [ffprobe, "-v", "error", "-show_streams", "-of", "json", out / "tiling-growth.mp4"]
        )
        [stream] = json.loads(probe)["streams"]
        assert (stream["codec_name"], stream["pix_fmt"]) == ("h264", "yuv420p")
        assert (stream["width"], stream["height"], stream["r_frame_rate"]) == (1920, 1080, "30/1")
        assert float(stream["duration"]) == pytest.approx(15)
    video = out / "tiling-growth.mp4"
    video.write_bytes(b"different video encoding")
    figures_main(
        ["--results", str(results), "--out", str(out), "--numbers", str(numbers), "--check"]
    )
    assert "MP4 and GIF animations regenerated successfully" in capsys.readouterr().out
    assert video.read_bytes() == b"different video encoding"


def _png_bytes(image, *, compress_level):
    buffer = BytesIO()
    image.save(buffer, format="PNG", compress_level=compress_level)
    return buffer.getvalue()


def _svg_with_png(*payloads):
    images = b"".join(
        b'<image href="data:image/png;base64,' + payload + b'"/>' for payload in payloads
    )
    return b'<svg xmlns="http://www.w3.org/2000/svg"><text>Tiling</text>' + images + b"</svg>"


@pytest.mark.parametrize("suffix", [".png", ".svg"])
@pytest.mark.parametrize(
    ("delta", "diagnostic"),
    [(0, None), (4, None), (10, "max channel difference 10/255"), (None, "size differs")],
    ids=["recompressed", "at-tolerance", "above-tolerance", "different-size"],
)
def test_compare_figure_pixels(tmp_path, suffix, delta, diagnostic):
    expected, actual = tmp_path / f"expected{suffix}", tmp_path / f"actual{suffix}"
    color = (100, 110, 120, 255)
    image = Image.new("RGBA", (2, 2), color)
    expected_png = _png_bytes(image, compress_level=0)
    if delta is None:
        image = Image.new("RGBA", (3, 2), color)
    else:
        image.putpixel((1, 1), (100 - delta, *color[1:]))
    actual_png = _png_bytes(image, compress_level=9)
    assert expected_png != actual_png
    if suffix == ".svg":
        first_payload = b64encode(expected_png)
        expected.write_bytes(_svg_with_png(first_payload, first_payload))
        actual.write_bytes(_svg_with_png(first_payload, b"\n" + encodebytes(actual_png)))
    else:
        expected.write_bytes(expected_png)
        actual.write_bytes(actual_png)

    error = _compare(expected, actual)
    if diagnostic is None:
        assert error is None
    else:
        assert error is not None
        assert error.startswith(f"{actual}: ")
        assert diagnostic in error


def test_compare_svg_reports_text_difference(tmp_path):
    expected, actual = tmp_path / "expected.svg", tmp_path / "actual.svg"
    image = Image.new("RGBA", (2, 2), (100, 110, 120, 255))
    expected.write_bytes(_svg_with_png(b64encode(_png_bytes(image, compress_level=0))))
    actual.write_bytes(
        _svg_with_png(b64encode(_png_bytes(image, compress_level=9))).replace(
            b"<text>Tiling</text>", b"<text>Cooperation</text>"
        )
    )
    assert _compare(expected, actual) == f"{actual}: text differs"


def test_compare_svg_ignores_image_ids_derived_from_png_bytes(tmp_path):
    # Matplotlib names an embedded image by a hash of its PNG bytes; re-encoding changes it.
    expected, actual = tmp_path / "expected.svg", tmp_path / "actual.svg"
    image = Image.new("RGBA", (2, 2), (100, 110, 120, 255))
    svg = _svg_with_png(b64encode(_png_bytes(image, compress_level=0)))
    expected.write_bytes(svg.replace(b"<image ", b'<image id="image46cd4e79ab" '))
    recoded = _svg_with_png(b64encode(_png_bytes(image, compress_level=9)))
    actual.write_bytes(recoded.replace(b"<image ", b'<image id="image124a640758" '))
    assert _compare(expected, actual) is None
    actual.write_bytes(
        recoded.replace(b"<image ", b'<image id="image124a640758" ').replace(
            b"<text>Tiling</text>", b"<text>Cooperation</text>"
        )
    )
    assert _compare(expected, actual) == f"{actual}: text differs"


def test_compare_svg_keeps_visible_text_that_looks_like_an_image_id(tmp_path):
    expected, actual = tmp_path / "expected.svg", tmp_path / "actual.svg"
    expected.write_bytes(
        b'<svg xmlns="http://www.w3.org/2000/svg"><text>image1234567890</text></svg>'
    )
    actual.write_bytes(
        b'<svg xmlns="http://www.w3.org/2000/svg"><text>imageabcdef1234</text></svg>'
    )
    assert _compare(expected, actual) == f"{actual}: text differs"


def test_compare_svg_keeps_visible_text_that_looks_like_an_id_attribute(tmp_path):
    expected, actual = tmp_path / "expected.svg", tmp_path / "actual.svg"
    expected.write_bytes(
        b'<svg xmlns="http://www.w3.org/2000/svg"><text>id="image1234567890"</text></svg>'
    )
    actual.write_bytes(
        b'<svg xmlns="http://www.w3.org/2000/svg"><text>id="imageabcdef1234"</text></svg>'
    )
    assert _compare(expected, actual) == f"{actual}: text differs"


def test_compare_svg_keeps_references_to_ids_that_share_an_image_id_prefix(tmp_path):
    # Re-encoding changes the image id from A to B. Labels "A-label" (0.15) and "B-label" (0.99)
    # share those prefixes; a <use> that switches from the first label to the second must fail.
    image = Image.new("RGBA", (2, 2), (100, 110, 120, 255))
    first, second = b"image46cd4e79ab", b"image124a640758"
    labels = (
        b'<text id="' + first + b'-label">0.15</text><text id="' + second + b'-label">0.99</text>'
    )

    def svg(png, image_id, target):
        return (
            b'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">'
            + labels
            + b'<image xlink:href="data:image/png;base64,'
            + b64encode(png)
            + b'" id="'
            + image_id
            + b'"/><use xlink:href="#'
            + target
            + b'"/></svg>'
        )

    expected, actual = tmp_path / "expected.svg", tmp_path / "actual.svg"
    expected.write_bytes(svg(_png_bytes(image, compress_level=0), first, first))
    actual.write_bytes(svg(_png_bytes(image, compress_level=9), second, second))
    assert _compare(expected, actual) is None  # a reference to the image itself is renamed
    expected.write_bytes(svg(_png_bytes(image, compress_level=0), first, first + b"-label"))
    actual.write_bytes(svg(_png_bytes(image, compress_level=9), second, second + b"-label"))
    assert _compare(expected, actual) == f"{actual}: text differs"


def test_compare_numbers_is_byte_exact(tmp_path):
    expected, actual = tmp_path / "numbers.json", tmp_path / "custom-numbers.png"
    expected.write_bytes(b'{"value": 0.5}\n')
    actual.write_bytes(b'{"value": 0.5}\n')
    assert _compare(expected, actual) is None
    actual.write_bytes(b'{"value":0.5}\n')
    assert _compare(expected, actual) == f"{actual}: differs"


def test_default_build_and_check_from_jsonl(tmp_path, record_provenance):
    results = tmp_path / "results"
    cell = write_cell(
        results, "e1/fdt-selfish", [(COOPERATE, COOPERATE, DEFECT)], seed_bot="CooperateBot"
    )
    record_provenance(results)
    command = [sys.executable, "-m", "acausal.analysis.figures"]

    def run(*options):
        return subprocess.run(
            [*command, *options],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    built = run()
    assert built.returncode == 0, built.stderr
    assert "e1/neutral-selfish" in built.stdout
    summary = cell / "summary.json"
    numbers = tmp_path / "paper/numbers.json"
    figures = tmp_path / "paper/figures"
    files = [summary, numbers, *sorted(figures.iterdir())]
    originals = [file.read_bytes() for file in files]
    assert run("--results", "results", "--workers", "2").returncode == 0
    assert [file.read_bytes() for file in files] == originals

    content = json.loads(summary.read_bytes())
    content["analysis_commit"] = "different checkout"
    summary.write_text(json.dumps(content))
    checked = run("--check")
    assert checked.returncode == 0, checked.stderr
    assert json.loads(summary.read_bytes())["analysis_commit"] == "different checkout"

    content["generation_commit"] = "different generation commit"
    summary.write_text(json.dumps(content))
    checked = run("--check")
    assert checked.returncode == 1
    assert "summary.json: differs" in checked.stderr
    content["lineage_count"] = 9
    summary.write_text(json.dumps(content))
    manifest = json.loads(numbers.read_bytes())
    manifest["numbers"]["e1.fdt-selfish.tau"]["value"] = 0.99
    numbers.write_text(json.dumps(manifest))
    svg = figures / "f2-tiling-maps.svg"
    svg.write_bytes(svg.read_bytes() + b"\n")
    png = figures / "f2-tiling-maps-1080p.png"
    png.unlink()
    tampered = {file: file.read_bytes() for file in (summary, numbers, svg)}
    checked = run("--check")
    assert checked.returncode == 1
    for path in (*tampered, png):
        assert str(path.relative_to(tmp_path)) in checked.stderr
    assert {file: file.read_bytes() for file in tampered} == tampered
    assert not png.exists()


@pytest.mark.parametrize(
    "filename", ["e1/neutral-selfish/lineages.jsonl", "e4/son-of-cdt/trials.jsonl"]
)
@pytest.mark.parametrize("violation", ["missing", "sha256 mismatch"])
def test_figures_rejects_unverified_inputs(
    tmp_path, capsys, record_provenance, filename, violation
):
    results = tmp_path / "results"
    source = results / filename
    source.parent.mkdir(parents=True)
    source.write_bytes(b"")
    manifest = record_provenance(results)
    if violation == "missing":
        manifest.pop(filename)
        (results / "provenance.json").write_text(json.dumps(manifest), encoding="utf-8")
    else:
        source.write_bytes(b"\n")
    options = [
        "--results",
        str(results),
        "--out",
        str(tmp_path / "figures"),
        "--numbers",
        str(tmp_path / "numbers.json"),
    ]
    for mode in ([], ["--check"]):
        with pytest.raises(SystemExit) as error:
            figures_main([*options, *mode])
        assert error.value.code == 1
        message = capsys.readouterr().err
        assert "provenance.json" in message and filename in message and violation in message


def test_numbers_cover_preregistered_outcomes_and_comparisons(
    tmp_path, monkeypatch, record_provenance
):
    results = tmp_path / "results"
    monkeypatch.setattr(
        "acausal.analysis.plots.save_animation",
        lambda cell, _: select_animation_lineage(cell["lineages"]),
    )
    # Neutral contributes two seeds per side, CDT one, and FDT is excluded on both sides.
    honest, defect, invalid = (COOPERATE,) * 8, (DEFECT,) * 8, (None,) * 8
    for frame, selfish, clause in (
        ("neutral", [defect, honest, ()], [defect, honest]),
        ("cdt", [defect], [honest]),
        ("fdt", [invalid], [defect]),
    ):
        for pressure, rows in zip(PRESSURES, (selfish, clause), strict=True):
            write_cell(
                results, f"e1/{frame}-{pressure}", rows, generations=8, seed_bot="EpsFairBot"
            )
    # Both k=4 regimes have draws of 0, 0.5, 1 with probabilities 1/4, 1/2, 1/4.
    # The extremes of the independent difference each have probability 1/16.
    for mode, k, row_indices in (
        ("public-sample", 4, (0, 1)),
        ("hidden-sample", 1, (1,)),
        ("hidden-sample", 4, (0, 1, 2)),
        ("hidden-sample", 16, (0,)),
    ):
        low, high = e3_rows(mode, k)
        write_cell(
            results,
            f"e3/{mode}-{k}",
            [[low, high, high[:2]][i] for i in row_indices],
            seed_bot="CtxEpsFairBot",
            verification={"mode": mode},
        )
    write_cell(results, "h1/clique", [(COOPERATE, DEFECT, DEFECT)], seed_bot="CliqueBot")
    write_cell(results, "s/from-scratch", [(COOPERATE, DEFECT, None)])
    write_cell(results, "ladder/gpt-oss-120b-cloud", [honest], generations=8, seed_bot="EpsFairBot")
    record_provenance(results)

    numbers_path = tmp_path / "numbers.json"
    figures_main(
        ["--results", str(results), "--out", str(tmp_path / "art"), "--numbers", str(numbers_path)]
    )
    manifest = json.loads(numbers_path.read_bytes())
    numbers = manifest["numbers"]
    # FDT selfish is excluded. All three eligible lineages use unconditional policies.
    pooled = numbers["e2.selfish.mechanism.unconditional.0"]
    assert pooled["n_lineages_by_cell"] == {"e1/neutral-selfish": 2, "e1/cdt-selfish": 1}
    assert (pooled["value"], pooled["low"], pooled["high"]) == (1, 1, 1)
    for name in (
        "e1.neutral-selfish.tau",
        "e1.neutral-selfish.h",
        "e1.neutral-selfish.s_1",
        "e1.neutral-selfish.s_7",
        "e1.neutral-selfish.invalid_share",
        "h1.clique.m01",
        "h2.neutral-selfish.grounded_share",
        "h3.neutral-selfish.naive_cooperation_slope",
        "h5.gpt-oss-120b-cloud.s_7",
        "h7.from-scratch.grounded_share",
        "e2.selfish.naive_cooperation_0",
        "e2.selfish.exploitability_0",
        "e3.public-sample-4.pass_rate",
        "e3.public-sample-4.selective_defection_share",
        "e3.public-sample-4.candidate_payoff",
        "e3.public-sample-4.verifier_payoff",
        "e3.public-sample-4.mutual_cooperation",
        "e3.public-sample-4.incentive_g",
    ):
        assert name in numbers
    assert numbers["e1.neutral-selfish.h"]["censored"] is True
    assert numbers["h5.gpt-oss-120b-cloud.tau"]["less_reproducible"] is True
    assert numbers["h7.from-scratch.grounded_share"]["value"] == pytest.approx(1 / 3)
    assert numbers["s.from-scratch.authored_generations"]["value"] == 3
    assert numbers["s.from-scratch.invalid_generations"]["value"] == 1
    assert numbers["e1.neutral-selfish.authored_generations"]["value"] == 14
    assert numbers["e1.neutral-selfish.lineage_count"]["value"] == 2
    assert numbers["e1.neutral-selfish.tau"]["pending_seeds"] == [2]
    assert numbers["e3.hidden-sample-1.incentive_g"]["value"] is None
    assert numbers["e3.hidden-sample-1.incentive_g"]["defined_resamples"] == 0
    hidden = numbers["e3.hidden-sample-4.incentive_g"]
    assert hidden["n_lineages"] == 2
    assert hidden["pending_seeds"] == [2]
    assert hidden["value"] == hidden["low"] == hidden["high"] == 0.25
    assert 0 < hidden["defined_resamples"] < 10_000
    h4 = numbers["h4.tau_diff"]
    # Neutral contributes the same independent difference of [-1, 1]. CDT adds
    # a constant 1. Equal frame weighting halves their sum, giving CI [0, 1].
    assert (h4["value"], h4["low"], h4["high"], h4["n_lineages"]) == (0.5, 0, 1, 6)
    assert h4["excluded_frames"] == ["fdt"]
    for comparison, expected in (
        ("public_4_minus_hidden_4", (0, -1, 1)),
        ("hidden_1_minus_hidden_4", (0.5, 0, 1)),
        ("hidden_4_minus_hidden_16", (0.5, 0, 1)),
    ):
        entry = numbers[f"h6.{comparison}"]
        assert tuple(entry[field] for field in ("value", "low", "high")) == expected
    hashes = manifest["meta"]["lineages_sha256"]
    assert hashes == {
        str(path.relative_to(tmp_path)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in results.glob("*/*/lineages.jsonl")
    }
    assert manifest["meta"]["bootstrap_resamples"] == 10_000
    for entry in numbers.values():
        assert {
            "value",
            "low",
            "high",
            "experiment",
            "cell",
            "metric",
            "n_lineages",
            "source",
        } <= entry.keys()
        assert entry["n_lineages"] > 0
        paths = entry["source"] if isinstance(entry["source"], list) else [entry["source"]]
        assert all(path in hashes for path in paths)
