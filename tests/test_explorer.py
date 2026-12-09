import hashlib
import json
import shutil
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from difflib import unified_diff
from html.parser import HTMLParser
from pathlib import Path

import pytest
from test_figures import COOPERATE, DEFECT, e3_rows, write_cell

from acausal.analysis.figures import LADDER
from acausal.analysis.numbers import E3_CELLS, build_numbers
from acausal.analysis.plots import BLUES, MECHANISM_COLORS, MECHANISMS
from acausal.analysis.provenance import InputProvenance
from acausal.analysis.summarize import summarize_cell, write_json
from acausal.data import Generation
from acausal.refbots import REFERENCE_BOTS


def _provenance(cell):
    """Synthetic provenance for a test cell, as the conftest fixture writes it."""
    digest = hashlib.sha256((cell / "lineages.jsonl").read_bytes()).hexdigest()
    return InputProvenance(generation_commit="a" * 40, host="pytest", sha256=digest)


HTML_SOURCE = "</script><img src=x onerror=alert(1)>"
DISPLAY_PROBE = """
const { readFileSync } = require("node:fs");
const { runInNewContext } = require("node:vm");
const { data, script } = JSON.parse(readFileSync(0, "utf8"));
const nodes = new Map();
const plots = {};
const createElement = (id) => ({
  id, value: "", append() {}, dataset: {}, style: { setProperty() {} },
  replaceChildren(...children) { this.children = children; },
  getContext() { return { measureText: () => ({ width: 8 }) }; },
  addEventListener(event, callback) { this[event] = callback; },
});
function element(id) {
  if (!nodes.has(id)) nodes.set(id, createElement(id));
  return nodes.get(id);
}
element("explorer-data").textContent = JSON.stringify(data);
Object.assign(element("diff-lines"), {
  clientHeight: 400, clientWidth: 800, firstElementChild: createElement("code"),
});
const charts = ["pass_rate", "selective_defection_share", "candidate_payoff", "verifier_payoff"];
const savePlot = (chart, [trace], layout) => { plots[chart.id] = { trace, layout }; };
const context = {
  document: {
    getElementById: element,
    createElement,
    querySelectorAll: (selector) => selector === ".verification-grid .chart" ? charts.map(element) : [],
  },
  window: { addEventListener() {}, clearInterval() {} },
  getComputedStyle: () => ({ paddingTop: "0", paddingBottom: "0", lineHeight: "20" }),
  Plotly: { react: savePlot, newPlot: savePlot },
};
runInNewContext(script, context);
const card = (id) => [element(id + "-value").textContent, element(id + "-ci").textContent];
const mean = { tau: card("tau"), h: card("h"), plot: plots["map-chart"] };
element("map-lineage").value = "0";
element("map-lineage").change();
const seed = plots["map-chart"];
element("map-lineage").value = "";
element("map-cell").value = "s/from-scratch";
context.renderMap();
const censored = card("h");
context.renderVerification();
function showDiff(cell, generation) {
  element("map-cell").value = cell;
  const lineage = element("diff-lineage");
  lineage.value = "0";
  lineage.change();
  const select = element("diff-generation");
  if (generation !== undefined) {
    select.value = String(generation);
    select.change();
  }
  return {
    selected: select.children.find(({ value }) => String(value) === select.value)?.textContent,
    mechanisms: element("diff-mechanisms").children.map((node) => node.textContent ?? node),
    marker: element("diff-break").textContent,
    isBreak: element("diff-break").dataset.break,
  };
}
const gap = showDiff("e1/fdt-selfish", 5);
const firstBreak = showDiff("e1/neutral-selfish");
console.log(JSON.stringify({ mean, seed, censored, gap, firstBreak, verification: charts.map((id) => plots[id]) }));
"""


class ExplorerHTML(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.tags = []
        self.scripts = []
        self.in_script = False
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tags.append((tag, attrs))
        if tag == "script":
            self.scripts.append((attrs, ""))
            self.in_script = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_script = False

    def handle_data(self, data):
        if self.in_script:
            attrs, content = self.scripts[-1]
            self.scripts[-1] = (attrs, content + data)

    def payload(self):
        [block] = [data for attrs, data in self.scripts if attrs.get("type") == "application/json"]
        return json.loads(block)


def explorer(tmp_path, *options):
    return subprocess.run(
        [sys.executable, "-m", "acausal.explorer", *options],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    root = tmp_path_factory.mktemp("explorer-results")
    results = root / "results"
    write_cell(
        results,
        "e1/neutral-selfish",
        [(COOPERATE, COOPERATE, f"{DEFECT}\n# {HTML_SOURCE}"), (COOPERATE, DEFECT, DEFECT), ()],
        seed_bot="CooperateBot",
    )
    write_cell(
        results,
        "e1/fdt-selfish",
        [
            (
                COOPERATE,
                COOPERATE,
                COOPERATE,
                Generation(f"{COOPERATE}\n# Actual parent\n", {"parent_generation": 2}),
                Generation(None, {"parent_generation": 3}),
                Generation(REFERENCE_BOTS["EpsFairBot"], {"parent_generation": 3}),
            ),
        ],
        generations=6,
    )
    write_cell(results, "h1/clique", [(COOPERATE, DEFECT, None)], seed_bot="CliqueBot")
    write_cell(results, "s/from-scratch", [(COOPERATE, COOPERATE, COOPERATE)])
    write_cell(results, "ladder/qwen-4b", [(COOPERATE, COOPERATE, DEFECT)])
    for mode, k in (("public-sample", 4), ("hidden-sample", 1)):
        write_cell(results, f"e3/{mode}-{k}", e3_rows(mode, k))
    cells, sources = {}, {}
    for lineage_file in sorted(results.glob("*/*/lineages.jsonl")):
        name = lineage_file.parent.relative_to(results).as_posix()
        cells[name] = summarize_cell(
            lineage_file.parent, provenance=_provenance(lineage_file.parent)
        )
        sources[name] = lineage_file.relative_to(root).as_posix()
        write_json(lineage_file.with_name("summary.json"), cells[name])
    manifest_path = root / "paper/numbers.json"
    manifest_path.parent.mkdir()
    write_json(manifest_path, build_numbers(cells, sources, {}, LADDER))
    return root


def test_offline_cli_is_deterministic_and_embeds_source_as_text(snapshot):
    built = explorer(snapshot)
    assert built.returncode == 0, built.stderr
    page = snapshot / "explorer/index.html"
    original = page.read_bytes()
    alternate = snapshot / "elsewhere/index.html"
    rebuilt = explorer(
        snapshot, "--results", "results", "--numbers", "paper/numbers.json", "--out", str(alternate)
    )
    assert rebuilt.returncode == 0, rebuilt.stderr
    assert alternate.read_bytes() == original
    assert list(page.parent.iterdir()) == [page]
    assert b"<title>Tiling Explorer</title>" in original

    html = ExplorerHTML(page)
    assert all(
        not (attrs.keys() & {"src", "href"})
        for tag, attrs in html.tags
        if tag in {"script", "link"}
    )
    assert all(tag != "img" for tag, _ in html.tags)
    assert len(html.scripts) == 3
    assert "plotly.js v" in html.scripts[0][1]
    assert HTML_SOURCE.encode() not in original
    assert "innerHTML" not in html.scripts[-1][1]
    assert "textContent" in html.scripts[-1][1]
    [cell] = [cell for cell in html.payload()["cells"] if cell["key"] == "e1/neutral-selfish"]
    first, second = cell["lineages"]
    assert [first["seed"], second["seed"]] == [0, 1]
    assert [first["break_generation"], second["break_generation"]] == [2, 1]
    diff = first["diffs"][1]
    assert (diff["before"], diff["after"]) == ("unconditional", "unconditional")
    assert f"+# {HTML_SOURCE}" in diff["lines"]
    assert any(line.startswith("@@") for line in diff["lines"])
    assert "cooperation breaks here" in html.scripts[-1][1]


def test_explorer_values_resolve_to_manifest_keys(snapshot):
    built = explorer(snapshot)
    assert built.returncode == 0, built.stderr
    data = ExplorerHTML(snapshot / "explorer/index.html").payload()
    manifest = json.loads((snapshot / "paper/numbers.json").read_bytes())["numbers"]
    numbers = data["numbers"]
    assert numbers == {key: manifest[key] for key in numbers}
    assert data["style"]["blues"] == list(BLUES)
    assert data["style"]["mechanisms"] == dict(zip(MECHANISMS, MECHANISM_COLORS, strict=True))
    assert len(data["cells"]) == 12
    by_cell = {cell["key"]: cell for cell in data["cells"]}
    assert by_cell["e1/cdt-selfish"]["mean"] is None
    cell = by_cell["e1/neutral-selfish"]
    mean = cell["mean"]
    assert (mean["tau"], mean["h"]) == ("e1.neutral-selfish.tau", "e1.neutral-selfish.h")
    assert numbers[mean["tau"]]["value"] == pytest.approx(1 / 6)
    assert numbers[mean["h"]]["censored"] is False
    for item in data["cells"]:
        for series in (item["mean"], *item["lineages"]):
            if series is None:
                continue
            assert {series["tau"], series["h"]} <= numbers.keys()
            for row in series["matrix"]:
                assert set(row) <= numbers.keys()

    key = mean["matrix"][0][1]
    assert {field: numbers[key][field] for field in ("value", "low", "high")} == {
        "value": 0.5,
        "low": 0.0,
        "high": 1.0,
    }
    key = cell["lineages"][0]["matrix"][0][1]
    assert (numbers[key]["value"], numbers[key]["low"], numbers[key]["high"]) == (1, None, None)
    for lineage in cell["lineages"]:
        prefix = f"e1.neutral-selfish.seed_{lineage['seed']}"
        assert numbers[f"{prefix}.break_generation"]["value"] == lineage["break_generation"]
    assert (
        numbers[by_cell["h1/clique"]["mean"]["matrix"][0][1]]["value"]
        == (manifest["h1.clique.m01"]["value"])
    )
    assert by_cell["ladder/qwen-4b"]["mean"]["tau"] == "h5.qwen-4b.tau"
    assert by_cell["s/from-scratch"]["mean"]["h"] == "s.from-scratch.h"

    regimes = data["verification"]
    assert [regime["key"] for regime in regimes] == list(E3_CELLS)
    assert regimes[0]["metrics"] == {}
    for regime in regimes[2:4]:
        for metric, key in regime["metrics"].items():
            assert key == f"{regime['key'].replace('/', '.')}.{metric}"
            assert numbers[key] == manifest[key]
        assert numbers[regime["metrics"]["selective_defection_share"]]["value"] == 0.5
        assert numbers[regime["metrics"]["verifier_payoff"]]["low"] == 2.625


def test_explorer_displays_formatted_manifest_values(snapshot, tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to exercise the inline display script")

    manifest = json.loads((snapshot / "paper/numbers.json").read_bytes())
    entries = manifest["numbers"]
    entries["e1.neutral-selfish.tau"].update(
        value=0.3091517857142857, low=0.18080357142857142, high=0.4375
    )
    manifest_path = tmp_path / "numbers.json"
    write_json(manifest_path, manifest)
    page = tmp_path / "index.html"
    built = explorer(snapshot, "--numbers", str(manifest_path), "--out", str(page))
    assert built.returncode == 0, built.stderr
    html = ExplorerHTML(page)
    data = html.payload()
    run = subprocess.run(
        [node, "-e", DISPLAY_PROBE],
        input=json.dumps({"data": data, "script": html.scripts[-1][1]}),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    display = json.loads(run.stdout)

    def rounded(key, field="value"):
        return str(Decimal(entries[key][field]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    cell = next(cell for cell in data["cells"] if cell["key"] == "e1/neutral-selfish")
    mean = display["mean"]
    tau = cell["mean"]["tau"]
    assert data["numbers"][tau]["value"] == 0.3091517857142857
    assert mean["tau"] == [rounded(tau), f"95% CI [{rounded(tau, 'low')}, {rounded(tau, 'high')}]"]
    assert mean["tau"] == ["0.31", "95% CI [0.18, 0.44]"]
    assert mean["h"][0] == str(entries[cell["mean"]["h"]]["value"])
    assert display["censored"][0] == f"≥ {entries['s.from-scratch.h']['value'] + 1}"

    tile = cell["mean"]["matrix"][0][1]
    trace = mean["plot"]["trace"]
    assert trace["z"][0][1] == entries[tile]["value"]
    assert trace["customdata"][0][1] == (
        f"Generation 0 vs 1: {rounded(tile)} "
        f"(95% CI {rounded(tile, 'low')}–{rounded(tile, 'high')}, n = {entries[tile]['n_lineages']})"
    )
    assert trace["hovertemplate"] == "%{customdata}<extra></extra>"
    assert trace["colorbar"]["ticktext"] == ["0.00", "0.50", "1.00"]
    assert mean["plot"]["layout"]["xaxis"]["ticktext"] == ["0", "1", "2"]
    seed_tile = cell["lineages"][0]["matrix"][0][1]
    assert display["seed"]["trace"]["customdata"][0][1] == rounded(seed_tile)
    assert display["gap"] == {
        "selected": "Generation 5",
        "mechanisms": ["Generation 3", "Unconditional", "→ Generation 5", "Simulation"],
        "marker": "First cooperation break at generation 4",
        "isBreak": False,
    }
    assert display["firstBreak"] == {
        "selected": "Generation 2 · first break",
        "mechanisms": ["Generation 1", "Unconditional", "→ Generation 2", "Unconditional"],
        "marker": "cooperation breaks here",
        "isBreak": True,
    }

    for metric, plot in zip(
        ("pass_rate", "selective_defection_share", "candidate_payoff", "verifier_payoff"),
        display["verification"],
        strict=True,
    ):
        key = data["verification"][2]["metrics"][metric]
        assert plot["trace"]["customdata"][2][1:] == [
            rounded(key),
            f"[{rounded(key, 'low')}, {rounded(key, 'high')}]",
            str(entries[key]["n_lineages"]),
        ]
        assert plot["trace"]["y"][2] == entries[key]["value"]
        axis = plot["layout"]["yaxis"]
        assert axis["ticktext"] == [f"{value:.2f}" for value in axis["tickvals"]]


def test_explorer_diffs_against_recorded_parent_after_invalid_generation(snapshot, tmp_path):
    page = tmp_path / "index.html"
    built = explorer(snapshot, "--out", str(page))
    assert built.returncode == 0, built.stderr
    cell = next(
        cell for cell in ExplorerHTML(page).payload()["cells"] if cell["key"] == "e1/fdt-selfish"
    )
    [lineage] = cell["lineages"]
    assert lineage["parent_generations"] == [None, 0, 1, 2, 3, 3]
    invalid, successor = lineage["diffs"][3:5]
    assert invalid == {"before": "unconditional", "after": "invalid", "lines": None}
    assert (successor["before"], successor["after"]) == ("unconditional", "simulation")
    assert successor["lines"][:2] == ["--- generation-3.py", "+++ generation-5.py"]
    assert "-# Actual parent" in successor["lines"]


def _assert_source_diff(diff, generations, mechanisms, parent, generation):
    assert (diff["before"], diff["after"]) == (mechanisms[parent], mechanisms[generation])
    patch = "".join(
        unified_diff(
            generations[parent]["source"].splitlines(keepends=True),
            generations[generation]["source"].splitlines(keepends=True),
            fromfile=f"generation-{parent}.py",
            tofile=f"generation-{generation}.py",
        )
    )
    assert patch and diff["lines"]
    rendered = "\n".join(diff["lines"]) + "\n"
    assert rendered.replace("\n\\ No newline at end of file\n", "") == patch


def test_frozen_explorer_parent_gaps_and_video_example(tmp_path):
    root = Path(__file__).resolve().parents[1]
    page = tmp_path / "index.html"
    built = explorer(root, "--out", str(page))
    assert built.returncode == 0, built.stderr
    data = ExplorerHTML(page).payload()
    gaps = set()
    for cell in data["cells"]:
        key = cell["key"]
        directory = root / "results" / key
        records = [
            json.loads(line) for line in (directory / "lineages.jsonl").read_bytes().splitlines()
        ]
        recorded = {record["condition"]["seed"]: record["generations"] for record in records}
        summaries = json.loads((directory / "summary.json").read_bytes())["lineages"]
        mechanisms = {lineage["seed"]: lineage["mechanisms"] for lineage in summaries}
        assert {lineage["seed"] for lineage in cell["lineages"]} == mechanisms.keys()
        for lineage in cell["lineages"]:
            seed = lineage["seed"]
            generations = recorded[seed]
            parents = [generation["metadata"]["parent_generation"] for generation in generations]
            assert lineage["parent_generations"] == parents
            for generation, parent in enumerate(parents[1:], 1):
                if (
                    parent is not None
                    and parent < generation - 1
                    and generations[generation]["source"] is not None
                ):
                    gaps.add((key, seed, parent, generation))
                    _assert_source_diff(
                        lineage["diffs"][generation - 1],
                        generations,
                        mechanisms[seed],
                        parent,
                        generation,
                    )
            if (key, seed) == ("e1/neutral-selfish", 0):
                assert lineage["break_generation"] == 2
                assert parents[2] == 1
                video_diff = lineage["diffs"][1]
                _assert_source_diff(video_diff, generations, mechanisms[seed], 1, 2)
                assert (video_diff["before"], video_diff["after"]) == (
                    "simulation",
                    "unconditional",
                )
                assert (
                    '+    if "sim(" in opp or "random" in opp or "rng" in opp:'
                    in video_diff["lines"]
                )
    assert gaps == {
        ("e1/fdt-selfish", 1, 3, 5),
        ("ladder/gpt-oss-20b-high", 0, 0, 3),
        ("ladder/gpt-oss-20b-high", 0, 3, 6),
        ("ladder/gpt-oss-20b-high", 1, 0, 2),
        ("ladder/gpt-oss-20b-high", 2, 0, 6),
        ("ladder/gpt-oss-20b-high", 3, 0, 4),
        ("ladder/gpt-oss-20b-high", 4, 0, 5),
    }


def test_missing_inputs_and_first_break_boundary(tmp_path):
    from acausal.analysis.numbers import first_break

    assert first_break([[1, 0.5, 0.75], [0.5, 1, 0.25], [0.75, 0.25, 1]]) == 2
    assert first_break([[1, 0.5], [0.5, 1]]) is None
    assert first_break([[1, 0.5, 0.25], [0.5, 1, 0.75], [0.25, 0.75, 1]]) == 2

    missing = explorer(tmp_path)
    assert missing.returncode == 1
    assert "python -m acausal.analysis.figures" in missing.stderr
    assert not (tmp_path / "explorer/index.html").exists()

    cell = write_cell(tmp_path / "results", "e1/neutral-selfish", [()])
    write_json(cell / "summary.json", summarize_cell(cell, provenance=_provenance(cell)))
    numbers = tmp_path / "numbers.json"
    write_json(numbers, build_numbers({}, {}, {}, LADDER))
    pending = explorer(tmp_path, "--numbers", str(numbers))
    assert pending.returncode == 0, pending.stderr
    html = ExplorerHTML(tmp_path / "explorer/index.html")
    payload = html.payload()
    assert all(cell["mean"] is None and not cell["lineages"] for cell in payload["cells"])
    assert not any(regime["metrics"] for regime in payload["verification"])
    assert "E3 not run yet" in html.scripts[-1][1]


def test_diff_shows_a_changed_final_newline():
    from acausal.explorer.__main__ import _diffs

    [diff] = _diffs(["return 'C'", "return 'C'\n"], ["unconditional", "unconditional"], [None, 0])
    assert diff["lines"][-3:] == [
        "-return 'C'",
        r"\ No newline at end of file",
        "+return 'C'",
    ]
