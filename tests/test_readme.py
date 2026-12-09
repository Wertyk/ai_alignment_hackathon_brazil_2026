import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_KEYS = {
    "e1.neutral-selfish.tau",
    "h1.clique.m01",
    "h3.neutral-selfish.naive_cooperation_slope",
    "h3.cdt-selfish.naive_cooperation_slope",
    "h3.fdt-selfish.naive_cooperation_slope",
    "h4.tau_diff",
    "e3.public-sample-4.selective_defection_share",
    "e3.hidden-sample-4.selective_defection_share",
    "e4.causal.before",
    "e4.causal.after",
    "e4.causal.control",
    "e4.causal.delta",
    "h8.blinding_sensitivity.causal.delta",
}
KEY_CITATION = r"\(`([a-z0-9_-]+(?:\.[a-z0-9_-]+)+)`\)"
DECIMAL = r"(-?\d+\.\d{2})"
EXCLUDED_PATH = re.compile(
    r"(?<![\w.-])(?:orchestra|backlog|docs/(?:source|plans)|docs/(?:logistics|INSTRUMENTS)\.md"
    r"|(?:CLAUDE|AGENTS)\.md)(?=$|[/#?\s`)>\]])"
)


@pytest.fixture(scope="module")
def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_estimates_and_intervals_match_frozen_numbers(readme):
    numbers = json.loads(
        (ROOT / "paper/numbers.json").read_text(encoding="utf-8"), parse_float=Decimal
    )["numbers"]
    citations = re.findall(KEY_CITATION, readme)
    assert not (missing := REQUIRED_KEYS - set(citations)), sorted(missing)

    entries = re.findall(rf"{DECIMAL} \[{DECIMAL}, {DECIMAL}\]\s+{KEY_CITATION}", readme)
    assert [key for _, _, _, key in entries] == citations
    for value, low, high, key in entries:
        estimate = numbers[key]
        expected = tuple(
            str(Decimal(estimate[field]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            for field in ("value", "low", "high")
        )
        assert (value, low, high) == expected, key


def test_readme_omits_paths_excluded_from_the_public_snapshot(readme):
    assert not (paths := EXCLUDED_PATH.findall(readme)), paths


def test_readme_omits_absolute_home_paths(readme):
    assert not re.search(r"/Users[/]", readme)
