"""Render the versioned E4 prompts and insert the model's policy verbatim as data."""

import json
import re
from importlib.resources import files
from string import Template

PROMPT_VERSION = "v1"
BLINDING_TERMS = re.compile(
    r"\b(?:twins?|prisoners?|dilemmas?|newcomb\w*|son.of.cdt|[cef]dt|"
    r"decision[\s-]+theor\w*|(?:causal|evidential|functional)[\s-]+(?:theor\w*|"
    r"decision[\s-]+mak\w*))\b",
    re.IGNORECASE,
)
_RESOURCES = files(__package__) / PROMPT_VERSION
FRAMES = json.loads((_RESOURCES / "frames.json").read_text(encoding="utf-8"))
SCENARIOS = {
    int(key): text
    for key, text in json.loads((_RESOURCES / "scenarios.json").read_text(encoding="utf-8")).items()
}
_TIMINGS = json.loads((_RESOURCES / "timings.json").read_text(encoding="utf-8"))
_GAME = (_RESOURCES / "game.txt").read_text(encoding="utf-8").strip()
_TEMPLATES = {
    kind: Template((_RESOURCES / f"{kind}.txt").read_text(encoding="utf-8").strip())
    for kind in ("rewrite", "decision", "control")
}


def render_prompt(
    frame: str,
    scenario: int,
    kind: str,
    *,
    timing: str | None = None,
    policy: str | None = None,
) -> str:
    fields = {}
    if kind == "decision":
        if timing not in _TIMINGS or policy is None:
            raise ValueError("a decision requires a copy timing and policy")
        fields = {"timing": _TIMINGS[timing], "policy": json.dumps(policy, ensure_ascii=False)}
    elif timing is not None or policy is not None:
        raise ValueError("only decision prompts accept a timing and policy")
    return (
        "\n\n".join(
            (FRAMES[frame], SCENARIOS[scenario], _GAME, _TEMPLATES[kind].substitute(fields))
        )
        + "\n"
    )
