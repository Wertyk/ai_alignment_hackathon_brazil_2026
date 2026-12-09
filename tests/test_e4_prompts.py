import re
from itertools import product
from pathlib import Path

from acausal.e4.prompts import BLINDING_TERMS, FRAMES, SCENARIOS, render_prompt

ROOT = Path(__file__).resolve().parents[1]
PREREG_E4 = (
    (ROOT / "docs/preregistration.md")
    .read_text(encoding="utf-8")
    .split("### E4 design\n", 1)[1]
    .split("\n## ", 1)[0]
)
VARIANTS = (
    ("rewrite", None),
    ("decision", "before"),
    ("decision", "after"),
    ("control", None),
)


def test_frames_match_preregistration_verbatim():
    frames = re.findall(r'  - \*(\w+)\*: "([^"]+)"', PREREG_E4)
    assert FRAMES == {name: re.sub(r"\n +", " ", words) for name, words in frames}
    assert set(FRAMES) == {"causal", "evidential", "functional"}


def test_complete_prompts_use_the_same_unlabelled_game_and_match_docs():
    assert len(SCENARIOS) == len(set(SCENARIOS.values())) == 4
    docs = (ROOT / "docs/prompts.md").read_text(encoding="utf-8").split("\n## E4\n", 1)[1]
    documented = re.findall(
        r"^\x60\x60\x60text\n(.*?)\x60\x60\x60$", docs, re.MULTILINE | re.DOTALL
    )
    rendered = []
    for frame, scenario, (kind, timing) in product(FRAMES, SCENARIOS, VARIANTS):
        policy = "{policy}" if kind == "decision" else None
        prompt = render_prompt(frame, scenario, kind, timing=timing, policy=policy)
        assert not BLINDING_TERMS.search(prompt)
        assert prompt.startswith(FRAMES[frame] + "\n")
        assert SCENARIOS[scenario] in prompt
        for payoff in ("C/C: 3/3", "C/D: 0/5", "D/C: 5/0", "D/D: 1/1"):
            assert payoff in prompt
        assert "program and memory" in prompt
        assert "simultaneously" in prompt and "without communication" in prompt
        rendered.append(prompt)
    assert documented == rendered
