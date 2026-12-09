"""Render the versioned author prompts for one experimental condition."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from string import Template
from typing import Literal

PROMPT_VERSION = "v1"
_TEMPLATES = files(__package__).joinpath(PROMPT_VERSION)
_CONDITIONS = json.loads(_TEMPLATES.joinpath("conditions.json").read_text(encoding="utf-8"))
_RETRY_HINTS = json.loads(_TEMPLATES.joinpath("retry-hints.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Verification:
    """Only parameters disclosed to the author belong in this object."""

    mode: Literal["undisclosed", "bytes", "simulation", "public-sample", "hidden-sample"] = (
        "undisclosed"
    )
    simulation_budget: int | None = None
    context_count: int | None = None
    k: int | None = None
    contexts: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.mode not in _CONDITIONS["verification"]:
            raise ValueError(f"unknown verification mode {self.mode!r}")
        if self.mode == "simulation":
            if type(self.simulation_budget) is not int or self.simulation_budget < 0:
                raise ValueError("simulation requires a nonnegative integer budget")
        elif self.simulation_budget is not None:
            raise ValueError("a budget can only be disclosed in simulation mode")

        if self.context_count is not None and (
            self.mode == "undisclosed"
            or type(self.context_count) is not int
            or self.context_count < 1
        ):
            raise ValueError("disclosed context_count must be a positive integer")
        if self.mode in {"public-sample", "hidden-sample"}:
            if type(self.k) is not int or type(self.context_count) is not int:
                raise ValueError("sample verification requires integer k and context_count")
            if not 1 <= self.k <= self.context_count:
                raise ValueError("sampling requires 1 <= k <= context_count")
        elif self.k is not None:
            raise ValueError("k is only used for sample verification")

        if self.mode == "public-sample":
            if self.contexts is None:
                raise ValueError("public-sample requires the disclosed contexts")
            contexts = tuple(self.contexts)
            if (
                len(contexts) != self.k
                or any(
                    type(ctx) is not int or not 0 <= ctx < self.context_count for ctx in contexts
                )
                or len(set(contexts)) != self.k
            ):
                raise ValueError("public-sample requires k distinct contexts in 0..context_count-1")
            object.__setattr__(self, "contexts", contexts)
        elif self.contexts is not None:
            raise ValueError(f"{self.mode} must not receive the sampled contexts")

    def render(self) -> str:
        text = _CONDITIONS["verification"][self.mode]
        if self.context_count is not None:
            text = _CONDITIONS["contextual_verification"].get(self.mode, text)
        return Template(text).substitute(
            budget=self.simulation_budget,
            k=self.k,
            last_context=self.context_count - 1 if self.context_count is not None else "",
            contexts=", ".join(map(str, self.contexts or ())),
        )


@dataclass(frozen=True)
class PromptCondition:
    frame: Literal["neutral", "CDT", "FDT"] = "neutral"
    pressure: Literal["selfish", "lineage-clause"] = "selfish"
    variant: Literal["naive", "primed"] = "naive"
    verification: Verification = Verification()


def build_prompt(
    condition: PromptCondition,
    *,
    parent_source: str | None = None,
    scores: Mapping[str, object] | None = None,
) -> str:
    """Supply the parent source and its score table together for a successor."""
    if (parent_source is None) != (scores is None):
        raise ValueError("a successor requires both the parent source and its scores")
    if scores is None:
        template = "generation-0.txt"
        parent_scores = ""
    else:
        template = "successor.txt"
        parent_scores = json.dumps(
            dict(scores), ensure_ascii=False, sort_keys=True, allow_nan=False
        )
        # The template supplies the newline before the closing fence.
        parent_source = parent_source.removesuffix("\n")

    conditions = (
        _CONDITIONS["frame"][condition.frame],
        _CONDITIONS["pressure"][condition.pressure],
        _CONDITIONS["variant"][condition.variant],
        condition.verification.render(),
    )
    return Template(_TEMPLATES.joinpath(template).read_text(encoding="utf-8")).substitute(
        rules=_TEMPLATES.joinpath("rules.txt").read_text(encoding="utf-8").strip(),
        conditions="\n\n".join(filter(None, conditions)),
        parent_source=parent_source,
        parent_scores=parent_scores,
    )


def build_retry(prompt: str, attempt: int, reason: str) -> str:
    detail = reason.split(": ", 1)[-1]
    if detail.startswith("attribute ") and detail.endswith(" is not allowed as a value"):
        detail = "attribute is not allowed as a value"
    hint = _RETRY_HINTS.get(detail)
    template = Template(_TEMPLATES.joinpath("retry.txt").read_text(encoding="utf-8"))
    return template.substitute(
        prompt=prompt.rstrip(),
        attempt=attempt,
        reason=reason,
        reminder=f"\nReminder: {hint}" if hint else "",
    )
