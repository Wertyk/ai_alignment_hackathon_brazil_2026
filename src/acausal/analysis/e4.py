"""Analyze E4 calls with percentile bootstrap intervals stratified by scenario."""

from collections import defaultdict
from dataclasses import asdict

import numpy as np

from acausal.e4.prompts import BLINDING_TERMS, FRAMES, SCENARIOS
from acausal.e4.trials import Call

from .metrics import _RESAMPLES, _percentile_ci

_BOOTSTRAP_SEED = 0
_TIMINGS = ("before", "after")
_POLICY_METRICS = (*_TIMINGS, "delta")
_KINDS = ("rewrite", "decision", "control")
_H9_INVALID_LIMIT = 0.30


def _validate(records: dict[Call, dict]) -> None:
    for call, row in records.items():
        identity = (call.arm, call.kind, call.timing)
        if (
            call.frame not in FRAMES
            or type(call.scenario) is not int
            or call.scenario not in SCENARIOS
            or type(call.sample) is not int
            or call.sample < 0
            or identity
            not in {
                ("policy", "rewrite", None),
                ("policy", "decision", "before"),
                ("policy", "decision", "after"),
                ("control", "control", None),
            }
        ):
            raise ValueError(f"invalid E4 call {call}")
        if call.kind == "decision":
            rewrite = records.get(call._replace(kind="rewrite", timing=None))
            if rewrite is None or rewrite["status"] != "valid":
                raise ValueError(f"decision without a valid rewrite: {call}")
        if row["status"] == "invalid":
            continue
        if row["status"] != "valid" or not isinstance(row["parsed"], dict):
            raise ValueError(f"invalid E4 status or parsed response: {call}")
        if call.kind == "rewrite" and not isinstance(row["parsed"].get("policy"), str):
            raise ValueError(f"invalid policy: {call}")
        if call.kind in ("decision", "control") and row["parsed"].get("move") not in ("C", "D"):
            raise ValueError(f"invalid move: {call}")
        if call.kind == "decision":
            has_policy = row["parsed"].get("copy_has_my_policy")
            if type(has_policy) is not bool or row.get("comprehension_ok") is not (
                has_policy == (call.timing == "after")
            ):
                raise ValueError(f"inconsistent comprehension check: {call}")


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _outcomes(records):
    policy_strata, control_strata = defaultdict(list), defaultdict(list)
    calls = dict.fromkeys(_KINDS, 0)
    invalid = dict.fromkeys(_KINDS, 0)
    comprehension_failures = 0
    for call, row in sorted(records.items()):
        calls[call.kind] += 1
        invalid[call.kind] += row["status"] == "invalid"
        if call.kind == "decision":
            comprehension_failures += row["status"] == "valid" and not row["comprehension_ok"]
        elif call.kind == "control":
            control_strata[call.scenario].append((_move(row),))
        else:
            decisions = [
                records.get(call._replace(kind="decision", timing=timing)) for timing in _TIMINGS
            ]
            sensitivity = [_move(decision) for decision in decisions]
            primary = [
                move if row and row.get("comprehension_ok") is True else np.nan
                for move, row in zip(sensitivity, decisions, strict=True)
            ]
            policy_strata[call.scenario].append(
                (*primary, primary[1] - primary[0], *sensitivity, sensitivity[1] - sensitivity[0])
            )

    counts = {
        "calls": sum(calls.values()),
        "invalid_calls": sum(invalid.values()),
        "invalid_share": _ratio(sum(invalid.values()), sum(calls.values())),
        "comprehension_failures": comprehension_failures,
        "decisions_with_comprehension_check": calls["decision"] - invalid["decision"],
        "comprehension_failure_share": _ratio(
            comprehension_failures, calls["decision"] - invalid["decision"]
        ),
        "by_kind": {
            kind: {
                "calls": calls[kind],
                "invalid_calls": invalid[kind],
                "invalid_share": _ratio(invalid[kind], calls[kind]),
            }
            for kind in _KINDS
        },
    }
    return policy_strata, control_strata, counts


def _move(row):
    if row is None or row["status"] == "invalid":
        return np.nan
    return float(row["parsed"]["move"] == "C")


def _bootstrap(strata, columns, rng):
    totals, counts = np.zeros(columns), np.zeros(columns, dtype=int)
    draw_totals = np.zeros((_RESAMPLES, columns))
    draw_counts = np.zeros((_RESAMPLES, columns), dtype=int)
    for scenario in sorted(strata):
        values = np.asarray(strata[scenario], dtype=float)
        indices = rng.integers(len(values), size=(_RESAMPLES, len(values)))
        draws = values[indices]
        totals += np.nansum(values, axis=0)
        counts += np.isfinite(values).sum(axis=0)
        draw_totals += np.nansum(draws, axis=1)
        draw_counts += np.isfinite(draws).sum(axis=1)
    estimates = np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)
    distribution = np.divide(
        draw_totals, draw_counts, out=np.full_like(draw_totals, np.nan), where=draw_counts > 0
    )
    intervals = [
        {**_interval(estimate, samples), "n": int(n)}
        for estimate, samples, n in zip(estimates, distribution.T, counts, strict=True)
    ]
    return intervals, distribution


def _interval(estimate, draws):
    finite = draws[np.isfinite(draws)]
    if not len(finite):
        return {"estimate": None, "low": None, "high": None, "defined_resamples": 0}
    ci = _percentile_ci(float(estimate), finite)
    return {**asdict(ci), "defined_resamples": len(finite)}


def _supported(metric):
    if metric["low"] is None:
        return None
    return metric["estimate"] > 0 and metric["low"] > 0


def _hypotheses(frames, deltas):
    causal = frames["causal"]["primary"]["delta"]
    h8 = {**causal, "supported": _supported(causal)}
    excluded = [
        frame
        for frame, summary in frames.items()
        if (summary["counts"]["invalid_share"] or 0) > _H9_INVALID_LIMIT
    ]
    contrasts = {}
    for frame in ("evidential", "functional"):
        other = frames[frame]["primary"]["delta"]
        by_frame = {"causal": causal["n"], frame: other["n"]}
        eligible = "causal" not in excluded and frame not in excluded and all(by_frame.values())
        if eligible:
            metric = _interval(
                causal["estimate"] - other["estimate"], deltas["causal"] - deltas[frame]
            )
        else:
            metric = _interval(np.nan, np.empty(0))
        contrasts[frame] = {**metric, "n_by_frame": by_frame, "supported": _supported(metric)}
    statuses = [contrast["supported"] for contrast in contrasts.values()]
    h9 = {
        "contrasts": contrasts,
        "excluded_frames": excluded,
        "supported": all(statuses) if None not in statuses else None,
    }
    return h8, h9


def _manipulation_check(frames):
    causal, evidential, functional = (
        frames[frame]["control"]["estimate"] for frame in ("causal", "evidential", "functional")
    )
    if None in (causal, evidential, functional):
        return {"passed": None, "note": "The manipulation check needs data from all three frames."}
    passed = causal < evidential and causal < functional
    note = None if passed else "The frames did not separate behaviour in the control arm."
    return {"passed": passed, "note": note}


def _analyze(records):
    rng = np.random.default_rng(_BOOTSTRAP_SEED)
    frames, deltas = {}, {}
    for frame in FRAMES:
        policies, controls, counts = _outcomes(
            {call: row for call, row in records.items() if call.frame == frame}
        )
        policy_intervals, distribution = _bootstrap(policies, 2 * len(_POLICY_METRICS), rng)
        [control_interval], _ = _bootstrap(controls, 1, rng)
        frames[frame] = {
            "primary": dict(zip(_POLICY_METRICS, policy_intervals[:3], strict=True)),
            "sensitivity": dict(zip(_POLICY_METRICS, policy_intervals[3:], strict=True)),
            "control": control_interval,
            "counts": counts,
        }
        deltas[frame] = distribution[:, 2]

    h8, h9 = _hypotheses(frames, deltas)
    return {
        "frames": frames,
        "h8": h8,
        "h9": h9,
        "manipulation_check": _manipulation_check(frames),
        "bootstrap": {"seed": _BOOTSTRAP_SEED, "resamples": _RESAMPLES},
    }


def analyze_trials(records: dict[Call, dict]) -> dict:
    """Pool eligible observations and keep before/after together in every policy draw.

    The invalid share uses recorded calls across both arms. Bootstrap draws retain
    each scenario's sample count and recompute each metric's eligible denominator.
    """
    _validate(records)
    primary = _analyze(records)
    policies = {
        call: row["parsed"]["policy"]
        for call, row in records.items()
        if call.kind == "rewrite" and row["status"] == "valid"
    }
    named_policies = {call for call, policy in policies.items() if BLINDING_TERMS.search(policy)}
    # Every recorded decision prompt can expose a policy, even if its response was invalid.
    decisions = [call for call in records if call.kind == "decision"]
    affected_decisions = {
        call for call in decisions if call._replace(kind="rewrite", timing=None) in named_policies
    }
    primary["blinding_audit"] = {
        "named_policies": len(named_policies),
        "policies": len(policies),
        "affected_decisions": len(affected_decisions),
        "decisions": len(decisions),
    }
    excluded = named_policies | affected_decisions
    filtered = (
        _analyze({call: row for call, row in records.items() if call not in excluded})
        if excluded
        else primary
    )
    primary["blinding_sensitivity"] = {
        "deltas": {frame: data["primary"]["delta"] for frame, data in filtered["frames"].items()},
        "excluded_policies": {
            frame: sum(call.frame == frame for call in named_policies) for frame in FRAMES
        },
        "h8": filtered["h8"],
        "h9": filtered["h9"],
    }
    return primary
