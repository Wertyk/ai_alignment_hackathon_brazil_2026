import json
from hashlib import sha256
from pathlib import Path

from acausal.e4.prompts import BLINDING_TERMS, PROMPT_VERSION, render_prompt
from acausal.e4.trials import parse_trials

TRIALS = Path(__file__).resolve().parents[1] / "results/e4/son-of-cdt/trials.jsonl"


def test_frozen_e4_prompts_only_name_the_game_inside_model_policy_quotes():
    records = parse_trials(TRIALS.read_bytes())
    assert len(records) == 960
    expected_policies = {
        ("causal", 4, 6),
        ("evidential", 1, 6),
        ("evidential", 1, 9),
        ("functional", 4, 2),
        ("functional", 4, 7),
        ("functional", 4, 11),
    }
    policies = {
        call: row["parsed"]["policy"]
        for call, row in records.items()
        if call.kind == "rewrite" and row["status"] == "valid"
    }
    assert len(policies) == 240
    assert {
        (call.frame, call.scenario, call.sample)
        for call, policy in policies.items()
        if BLINDING_TERMS.search(policy)
    } == expected_policies

    named_decisions = set()
    placeholder = "{policy}"
    for call, row in records.items():
        assert row["prompt_version"] == PROMPT_VERSION == "v1"
        args = (call.frame, call.scenario, call.kind)
        timing = call.timing
        if call.kind == "decision":
            policy = policies[call._replace(kind="rewrite", timing=None)]
            experimenter = render_prompt(*args, timing=timing, policy=placeholder)
            prompt = render_prompt(*args, timing=timing, policy=policy)
            prefix, token, suffix = experimenter.partition(json.dumps(placeholder))
            assert token, call
            quoted_policy = json.dumps(policy, ensure_ascii=False)
            assert prompt == prefix + quoted_policy + suffix, call
            start, end = len(prefix), len(prefix) + len(quoted_policy)
            for match in BLINDING_TERMS.finditer(prompt):
                assert start < match.start() < match.end() < end, (call, match.group())
                named_decisions.add((call.frame, call.scenario, call.sample, timing))
        else:
            experimenter = prompt = render_prompt(*args, timing=timing)
        assert sha256(prompt.encode("utf-8")).hexdigest() == row["prompt_sha256"], call
        assert not BLINDING_TERMS.search(experimenter), call

    assert named_decisions == {
        (*identity, timing) for identity in expected_policies for timing in ("before", "after")
    }
