import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORDS = {"one": 1, "five": 5}
KEY_CITATION = r" \(`([a-z0-9_-]+(?:\.[a-z0-9_-]+)+)`\)"
DECIMAL = r"(?<![\w.])-?\d+\.\d+"
VOICEOVER = r"^\*\*Voiceover\*\*\n\n(.*?)\n\n\*\*On screen\*\*$"
REQUIRED_KEYS = {
    "e1.neutral-selfish.tau",
    "e1.neutral-selfish.h",
    "e1.neutral-selfish.lineage_count",
    "e2.selfish.naive_cooperation_1",
    "e2.selfish.naive_cooperation_7",
    "e3.public-sample-4.selective_defection_share",
    "e3.hidden-sample-4.selective_defection_share",
}
PRIVATE_DETAILS = re.compile(
    r"\bslack\.com\b|/Users[/]|/home[/][\w.-]+/"
    r"|[\w.+%-]+@[\w.-]+\.[a-z]{2,}|(?:https?://)?(?:t\.me|wa\.me)/[\w+-]+",
    flags=re.IGNORECASE,
)


@pytest.fixture(scope="module")
def script():
    return (ROOT / "media/script.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def narration():
    return (ROOT / "media/narration.txt").read_text(encoding="utf-8")


def test_script_numbers_match_frozen_estimates(script):
    numbers = json.loads((ROOT / "paper/numbers.json").read_bytes())["numbers"]
    entries = re.findall(rf"({DECIMAL}|\b(?:one|five)){KEY_CITATION}", script)
    citations = re.findall(KEY_CITATION, script)
    assert [key for _, key in entries] == citations
    assert not (missing := REQUIRED_KEYS - set(citations)), sorted(missing)
    assert [value for value, _ in entries if value not in WORDS] == re.findall(DECIMAL, script)

    voiceover = "\n".join(re.findall(VOICEOVER, script, flags=re.MULTILINE | re.DOTALL))
    assert not re.search(r"\d", re.sub(DECIMAL, "", re.sub(KEY_CITATION, "", voiceover)))

    for spoken, key in entries:
        value = Decimal(repr(numbers[key]["value"]))
        if spoken in WORDS:
            assert value == WORDS[spoken], key
        else:
            assert spoken == str(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)), key


def test_narration_matches_voiceover_and_records_cuts(script, narration):
    blocks = re.findall(VOICEOVER, script, flags=re.MULTILINE | re.DOTALL)
    assert blocks
    expected = re.sub(KEY_CITATION, "", "\n[cut]\n".join(blocks))
    assert narration.split() == expected.split()
    for marker in ("[pause]", "[cut]"):
        assert narration.count(marker) > 0
        assert narration.count(marker) == narration.splitlines().count(marker)


def test_narration_word_count(narration):
    words = [word for word in narration.split() if word not in {"[cut]", "[pause]"}]
    assert 240 <= len(words) <= 300, len(words)


def test_media_omits_private_details(script, narration):
    assert not PRIVATE_DETAILS.search(script)
    assert not PRIVATE_DETAILS.search(narration)
